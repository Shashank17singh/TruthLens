import { afterEach, describe, expect, it, vi } from 'vitest';
import { waitForBackend } from '../api/client';

describe('waitForBackend', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('does not attempt authentication while the model host is sleeping', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ status: 206 })
      .mockResolvedValueOnce({ status: 503 })
      .mockResolvedValueOnce({ status: 200, json: async () => ({ status: 'ok' }) });
    vi.stubGlobal('fetch', fetchMock);
    const check = waitForBackend();
    await vi.runAllTimersAsync();
    await expect(check).resolves.toBeUndefined();
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(fetchMock.mock.calls.every(([url]) => url === '/api/v1/healthz')).toBe(true);
  });

  it('gives actionable guidance after bounded readiness retries', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn().mockResolvedValue({ status: 503 });
    vi.stubGlobal('fetch', fetchMock);
    const check = waitForBackend();
    const assertion = expect(check).rejects.toMatchObject({ status: 503, code: 'backend_unavailable' });
    await vi.runAllTimersAsync();
    await assertion;
    expect(fetchMock).toHaveBeenCalledTimes(6);
  });
});
