import os
import datetime
import tempfile
from contextlib import nullcontext
import torch
from tqdm import tqdm
from omegaconf import OmegaConf
from transformers import CLIPTokenizer, CLIPTextModel, CLIPVisionModelWithProjection
from diffusers import AutoencoderKL
from defense import checkpoint_pickle

# IP-Adapter
from defense.faceshield.utils.unet.ip_adapter.ip_adapter import ImageProjModel
from defense.faceshield.utils.unet.ip_adapter.utils import is_torch2_available
if is_torch2_available():
    from defense.faceshield.utils.unet.ip_adapter.attention_processor import IPAttnProcessor2_0 as IPAttnProcessor, AttnProcessor2_0 as AttnProcessor
else:
    from defense.faceshield.utils.unet.ip_adapter.attention_processor import IPAttnProcessor, AttnProcessor

# Utility functions
from defense.faceshield.utils.utils import (
    get_loss_function,
    compute_vae_encodings,
    face_detection_mask,
    get_filelist,
    merge_image,
    save_png, scale_tensor, create_line_mask, apply_gaussian,
    AttentionStore
)

# Attack modules
from defense.faceshield.utils.unet.unet_attack import AttackUnet_IP_all, AttackCLIP
from defense.faceshield.utils.landmark.mtcnn_attack import mtcnn_attack
from defense.faceshield.utils.landmark.arcface_attack import AttackArcFace

# DCT tools
from defense.faceshield.utils.dct import dct_pass_filter, make_dct_basis, blockfy, encode, decode, deblockfy

def load_models(
    unet_config_path,
    model_path,
    image_encoder_path,
    pretrained_arcface50_path,
    pretrained_arcface100_path,
    pretrained_ip_adapter_path,
    device="cuda"
):
    """
    모든 모델을 전역적으로 로드하여 딕셔너리로 반환합니다.
    """
    if not torch.cuda.is_available():
        device = "cpu"

    print(f"Loading models to {device}...")
    config = OmegaConf.load(unet_config_path)

    models = {}
    models["tokenizer"] = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer")
    models["text_encoder"] = CLIPTextModel.from_pretrained(model_path, subfolder="text_encoder").requires_grad_(False).to(device)
    models["vae"] = AutoencoderKL.from_pretrained(model_path, subfolder="vae").requires_grad_(False).to(device)
    models["unet"] = AttackUnet_IP_all.from_pretrained(model_path, subfolder="unet", config_file=config, strict=False).requires_grad_(False).to(device)
    models["image_preprocess"] = AttackCLIP()
    models["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(image_encoder_path, subfolder="models/image_encoder").requires_grad_(False).to(device)
    models["face_embedder50"] = torch.load(pretrained_arcface50_path, map_location=device, weights_only=False, pickle_module=checkpoint_pickle).requires_grad_(False).to(device)
    models["face_embedder100"] = torch.load(pretrained_arcface100_path, map_location=device, weights_only=False, pickle_module=checkpoint_pickle).requires_grad_(False).to(device)
    models["id_preprocess"] = AttackArcFace()

    # ================================================== IP-Adapter Init =============================================== #
    image_proj_model = ImageProjModel(
        cross_attention_dim=models["unet"].config.cross_attention_dim,
        clip_embeddings_dim=models["image_encoder"].config.projection_dim,
        clip_extra_context_tokens=4,
    ).requires_grad_(False).to(device)

    # Init adapter modules
    attn_procs = {}
    unet_sd = models["unet"].state_dict()
    for name in models["unet"].attn_processors.keys():
        cross_attention_dim = None if name.endswith("attn1.processor") else models["unet"].config.cross_attention_dim
        if name.startswith("down_blocks"):
            block_id = int(name[len("down_blocks.")])
            hidden_size = models["unet"].config.block_out_channels[block_id]
        elif name.startswith("mid_block"):
            hidden_size = models["unet"].config.block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name[len("up_blocks.")])
            hidden_size = list(reversed(models["unet"].config.block_out_channels))[block_id]

        if cross_attention_dim is None:
            attn_procs[name] = AttnProcessor()
        else:
            layer_name = name.split(".processor")[0]
            weights = {
                "to_k_ip.weight": unet_sd[layer_name + ".to_k.weight"],
                "to_v_ip.weight": unet_sd[layer_name + ".to_v.weight"],
            }
            attn_procs[name] = IPAttnProcessor(hidden_size=hidden_size, cross_attention_dim=cross_attention_dim)
            attn_procs[name].load_state_dict(weights)

    models["unet"].set_attn_processor(attn_procs)
    adapter_modules = torch.nn.ModuleList(models["unet"].attn_processors.values()).requires_grad_(False).to(device)

    # Load state dict
    state_dict = torch.load(pretrained_ip_adapter_path, map_location=device, weights_only=True)
    image_proj_model.load_state_dict(state_dict["image_proj"], strict=True)
    adapter_modules.load_state_dict(state_dict["ip_adapter"], strict=True)

    models["image_proj_model"] = image_proj_model
    models["adapter_modules"] = adapter_modules

    # Pre-calculate encoder_hidden_states for common scenarios (empty text prompt)
    inputs = models["tokenizer"]([""], max_length=models["tokenizer"].model_max_length, padding="max_length", truncation=True, return_tensors="pt")
    models["encoder_hidden_states"] = models["text_encoder"](inputs.input_ids.to(device))[0]
    for model in models.values():
        if isinstance(model, torch.nn.Module):
            model.eval()

    print("Models loaded successfully.")
    return models

def attack(
    models,
    image_path,  # String path OR PIL Image for the server
    resize_shape=512,
    mtcnn_func_name="l1",
    arc_func_name="cosine",
    total_iter=30,
    step_size=1.0,
    noise_clamp=12,
    gpu_num=1,
    gpu_no=0,
    **kwargs
):
    device = torch.device(f"cuda:{gpu_no}" if torch.cuda.is_available() else "cpu")

    # Retrieve models from pre-loaded dictionary
    vae = models["vae"]
    unet = models["unet"]
    image_encoder = models["image_encoder"]
    face_embedder50 = models["face_embedder50"]
    face_embedder100 = models["face_embedder100"]
    id_preprocess = models["id_preprocess"]
    image_proj_model = models["image_proj_model"]
    image_preprocess = models["image_preprocess"]
    encoder_hidden_states = models["encoder_hidden_states"]

    # ============================================================================================================== #

    # Handle both file paths and PIL images
    if isinstance(image_path, str):
        src_list = get_filelist(image_path, ['png','jpg'])
        if len(src_list) == 0:
            src_list = [image_path]
    else:
        # If it's a PIL image, we might need to save it temporarily for face_detection_mask
        # For simplicity in this implementation, we assume we want to process it as [image_path] (PIL object)
        src_list = [image_path]

    num_samples = len(src_list)

    # Multi-gpu divide (if applicable)
    samples_split = num_samples // gpu_num
    remainder = num_samples % gpu_num
    if gpu_no < remainder:
        start_idx = gpu_no * (samples_split + 1)
        end_idx = start_idx + samples_split + 1
    else:
        start_idx = gpu_no * samples_split + remainder
        end_idx = start_idx + samples_split

    indices = list(range(start_idx, end_idx))
    gpu_samples = len(indices)
    src_list_rank = [src_list[i] for i in indices]

    # Filenames for saving
    if isinstance(image_path, str):
        filename_list = [f"{os.path.split(src_list_rank[id])[-1][:-4]}" for id in range(gpu_samples)]
    else:
        filename_list = ["input_image"]

    precision = torch.amp.autocast("cuda") if device.type == "cuda" else nullcontext()
    with tempfile.TemporaryDirectory(prefix="edgearmor-defense-") as workspace, torch.no_grad(), precision:
        for indice in range(gpu_samples):
            batchT = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            temp_save_dir = os.path.join(workspace, str(indice))
            os.makedirs(temp_save_dir, exist_ok=True)

            # Image load & Face Detection
            # Note: face_detection_mask expects a file path.
            # If we have a PIL image, we save it temporarily.
            input_img = src_list_rank[indice]
            if not isinstance(input_img, str):
                temp_path = os.path.join(workspace, f"input_{indice}.png")
                input_img.save(temp_path)
                input_img = temp_path

            face, _, _, back, coor = face_detection_mask(input_img, temp_save_dir, resize_shape, device)
            gt_face = face.clone().detach()

            # Loss functions
            mtcnn_loss_fn = get_loss_function(mtcnn_func_name)
            arc_loss_fn = get_loss_function(arc_func_name)

            # DCT Setup
            N = 8
            DCT_basis = make_dct_basis(N, device)
            low_pass_filter, _ = dct_pass_filter(device)

            # Identity Embeddings
            gt_50, gt_100 = id_preprocess.preprocess(gt_face)
            gt_id_50 = face_embedder50(gt_50.to(device))
            gt_id_100 = face_embedder100(gt_100.to(device))

            # UNet Initial Processing (Attention Store, etc.)
            var_controller = AttentionStore()
            gt_preprocessed = image_preprocess(gt_face)
            gt_encoded = image_encoder(gt_preprocessed).image_embeds
            gt_proj = image_proj_model(gt_encoded)
            stacked_encoder_hidden_states = torch.cat([encoder_hidden_states, gt_proj], dim=1)

            latents_query = compute_vae_encodings(face, vae, device, gt=True)
            timestep = torch.tensor([0], device=device)

            # Run initial UNet pass to get attention map
            unet(latents_query, timestep, stacked_encoder_hidden_states, store_controller=var_controller, unet_threshold=0.2)

            # PGD Loop
            with torch.enable_grad():
                delta = torch.zeros_like(gt_face, requires_grad=True).to(device)
                epochs = tqdm(range(total_iter), position=(indice*gpu_num+gpu_no), desc=f"[rank:{gpu_no}] batch {batchT}: {indice+1}/{gpu_samples}")
                for i in range(total_iter):
                    adv_face = (255*gt_face) + delta
                    adv_face = torch.clamp(adv_face, min=0, max=255)

                    # MTCNN Loss
                    mtcnn_loss = 0
                    if mtcnn_loss_fn:
                        mtcnn_loss = mtcnn_attack(2 * (adv_face/255) - 1, loss_fn=mtcnn_loss_fn, loss=mtcnn_loss, device=device)

                    # ArcFace Loss
                    adv_50, adv_100 = id_preprocess.preprocess(adv_face/255)
                    adv_id_50 = face_embedder50(adv_50)
                    id_loss_50 = arc_loss_fn(adv_id_50, gt_id_50)
                    id_loss = (-1) * id_loss_50

                    # Optimization Step
                    total_loss = 9*mtcnn_loss + 4*id_loss
                    total_loss.backward(retain_graph=True)
                    new_delta = step_size * torch.sign(delta.grad)

                    # Smooth and Filter
                    d_rgb = scale_tensor(new_delta)
                    mask = create_line_mask(temp_save_dir, d_rgb)
                    new_delta = apply_gaussian(temp_save_dir, new_delta, mask, 9, 5)

                    delta.data -= new_delta
                    grad_block, pad_size = blockfy(delta.data, N)
                    grad_dct = encode(grad_block, DCT_basis)
                    grad_dct_passed = grad_dct * low_pass_filter.expand(grad_dct.shape)
                    grad_block_passed = decode(grad_dct_passed, DCT_basis)
                    delta.data = deblockfy(grad_block_passed, pad_size)

                    delta.data = torch.clamp(delta.data, min=-noise_clamp, max=noise_clamp)
                    delta.grad = None

                    if i % 5 == 0 and device.type == "cuda":
                        torch.cuda.empty_cache()

            # Final Protected Face
            protected_face = torch.clamp((gt_face*255) + delta, 0, 255)/255

            # Optional: Merging with background (might need restoring coor/back logic)
            # For now, we follow the user's intent to just output the protected face or merged image
            from defense.faceshield.utils.utils import merge_image
            protected_img = merge_image(protected_face, back, temp_save_dir, coor)

            # Convert to PIL
            from torchvision.transforms import ToPILImage
            final_pil = ToPILImage()(protected_img.squeeze(0).cpu())

            # Clean up temp files
            if os.path.exists(temp_save_dir):
                import shutil
                shutil.rmtree(temp_save_dir)

            return final_pil

# Run through scripts/run_defense_server.py so model paths are repository-relative.
