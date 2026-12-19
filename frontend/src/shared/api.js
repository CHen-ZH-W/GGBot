export const authEvents = new EventTarget();

export async function request(path, { body, ...options } = {}) {
  const config = { credentials: 'same-origin', ...options };
  if (body instanceof FormData) config.body = body;
  else if (body !== undefined) {
    config.body = JSON.stringify(body);
    config.headers = { ...config.headers, 'Content-Type': 'application/json' };
  }
  const response = await fetch(path, config);
  if (response.status === 401 && !path.startsWith('/api/auth/')) {
    authEvents.dispatchEvent(new Event('signin'));
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || response.statusText || 'Request failed');
  return data;
}
