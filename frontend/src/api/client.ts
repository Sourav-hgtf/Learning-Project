export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const rawApiUrl = (typeof import.meta !== 'undefined' && (import.meta as any).env?.VITE_API_URL) || '';
const API_BASE = String(rawApiUrl).replace(/\/$/, '') + '/api/v1';

export async function fetchApi<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const rawToken = localStorage.getItem('auth_token');
  const token = rawToken && rawToken !== 'null' && rawToken !== 'undefined' ? rawToken : '';
  const headers = {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...options.headers,
  };

  try {
    const response = await fetch(`${API_BASE}${endpoint}`, {
      ...options,
      headers,
    });

    if (!response.ok) {
      if (
        response.status === 401 &&
        !endpoint.includes('/auth/login') &&
        !endpoint.includes('/auth/refresh') &&
        !endpoint.includes('/auth/me')
      ) {
        // Clear invalid or expired session tokens
        localStorage.removeItem('auth_token');
        localStorage.removeItem('refresh_token');
        localStorage.removeItem('auth_user');
        window.dispatchEvent(new CustomEvent('auth:unauthorized'));
      }

      const errorData = await response.json().catch(() => ({}));
      const detailMessage =
        typeof errorData.detail === 'string'
          ? errorData.detail
          : errorData.detail && typeof errorData.detail === 'object' && typeof errorData.detail.message === 'string'
          ? errorData.detail.message
          : Array.isArray(errorData.detail)
          ? errorData.detail.map((item: any) => item?.msg || String(item)).join('; ')
          : null;
      const message = detailMessage || errorData.error?.message || `API error: ${response.status}`;
      throw new ApiError(message, response.status);
    }

    return await response.json();
  } catch (err) {
    throw err;
  }
}
