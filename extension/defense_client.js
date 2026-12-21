export const DEFENSE_URL = "http://127.0.0.1:8766/generate-defense";
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

export async function generateDefense(file, {
  apiKey = "", signal, timeoutMs = 300000, fetchImpl = fetch,
} = {}) {
  if (!file || !file.size || file.size > MAX_IMAGE_BYTES) {
    throw new Error("보호할 이미지는 10MB 이하의 비어 있지 않은 파일이어야 합니다.");
  }
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 32768) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 32768));
  }
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener("abort", abort, { once: true });
  if (signal?.aborted) controller.abort();
  const timer = setTimeout(abort, timeoutMs);
  try {
    const headers = { "Content-Type": "application/json" };
    if (apiKey.trim()) headers["X-API-Key"] = apiKey.trim();
    const response = await fetchImpl(DEFENSE_URL, {
      method: "POST", headers, signal: controller.signal,
      body: JSON.stringify({ image_base64: btoa(binary) }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(typeof payload?.detail === "string"
        ? payload.detail : `방어 서버 오류 (HTTP ${response.status})`);
    }
    if (payload?.status !== "success" || payload.media_type !== "image/png" ||
        typeof payload.image_base64 !== "string") {
      throw new Error("방어 서버의 이미지 응답이 올바르지 않습니다.");
    }
    let protectedBytes;
    try {
      protectedBytes = Uint8Array.from(atob(payload.image_base64), c => c.charCodeAt(0));
    } catch {
      throw new Error("보호 이미지 데이터를 읽을 수 없습니다.");
    }
    if (![137, 80, 78, 71, 13, 10, 26, 10].every((value, i) => protectedBytes[i] === value)) {
      throw new Error("방어 서버가 PNG 이미지를 반환하지 않았습니다.");
    }
    return { blob: new Blob([protectedBytes], { type: "image/png" }), elapsedMs: payload.server_elapsed_ms };
  } catch (error) {
    if (controller.signal.aborted) {
      throw new Error("보호 요청이 취소되었거나 5분 제한을 넘었습니다. 서버 작업이 계속될 수 있으니 완료 후 다시 시도하세요.");
    }
    if (error instanceof TypeError) {
      throw new Error("로컬 방어 서버에 연결할 수 없습니다. 방어 서버를 실행한 뒤 다시 시도하세요.");
    }
    throw error;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}
