// Trống: gọi /api cùng origin (Vite dev proxy hoặc nginx chuyển tới backend).
const API_URL =
  import.meta.env.VITE_API_URL ?? '';

export async function getCreator(
  username: string
) {
  const response = await fetch(
    `${API_URL}/api/creators/${encodeURIComponent(username)}`
  );

  if (!response.ok) {
    throw new Error("Failed to fetch creator");
  }

  return response.json();
}