import { apiClient } from '../api';

const jobId = '11d5b273-0606-44ec-ba9a-580c7b7e8444';
const bytes = new Uint8Array([0x50, 0x4b, 3, 4, 0, 0, 0, 0]).buffer;
const get = (apiClient as any).client.get as jest.Mock;
const makeURL = URL.createObjectURL;
const revokeURL = URL.revokeObjectURL;

describe('presentation downloads', () => {
  let clicked: HTMLAnchorElement[];
  beforeEach(() => {
    jest.useFakeTimers();
    get.mockReset();
    clicked = [];
    URL.createObjectURL = jest.fn(() => 'blob:deck');
    URL.revokeObjectURL = jest.fn();
    jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      clicked.push(this);
    });
  });

  afterEach(() => {
    jest.runOnlyPendingTimers();
    jest.useRealTimers();
    jest.restoreAllMocks();
    URL.createObjectURL = makeURL;
    URL.revokeObjectURL = revokeURL;
  });

  it('uses the authenticated client and keeps UTF-8 filenames from the API', async () => {
    const filename = 'Обзор исследований.pptx';
    get.mockResolvedValueOnce({
      data: bytes,
      headers: { 'content-disposition': `attachment; filename="____.pptx"; filename*=UTF-8''${encodeURIComponent(filename)}` },
    });

    await apiClient.downloadPresentation(jobId);

    expect(get).toHaveBeenCalledWith(
      `/api/v1/presentations/${jobId}/download`,
      expect.objectContaining({ responseType: 'arraybuffer', suppressToast: true })
    );
    expect(URL.createObjectURL).toHaveBeenCalledWith(expect.objectContaining({
      type: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
      size: bytes.byteLength,
    }));
    expect(clicked).toHaveLength(1);
    expect(clicked[0].download).toBe(filename);
    expect(clicked[0].isConnected).toBe(false);
    expect(URL.revokeObjectURL).not.toHaveBeenCalled();
    jest.runOnlyPendingTimers();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:deck');
  });

  it.each([
    ['attachment; filename="Minutes.pptx"; filename*=utf-8\'\'%zz.pptx', 'Minutes.pptx'],
    ['attachment; filename="deck.exe"', `presentation_${jobId}.pptx`],
    ['', `presentation_${jobId}.pptx`],
  ])('falls back when the filename is unusable (%s)', async (header, filename) => {
    get.mockResolvedValueOnce({ data: bytes, headers: { 'content-disposition': header } });
    await apiClient.downloadPresentation(jobId);
    expect(clicked[0].download).toBe(filename);
  });

  it.each([400, 401, 403, 404, 500])('does not save HTTP %i as a file', async status => {
    get.mockRejectedValueOnce({ response: { status } });
    await expect(apiClient.downloadPresentation(jobId)).rejects.toThrow(/presentation/i);
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });

  it.each(['', 'PK', '{"detail":"not ready"}', '<html>Login</html>'])('rejects a non-PPTX success response (%s)', async text => {
    const data = Uint8Array.from(text, c => c.charCodeAt(0)).buffer;
    get.mockResolvedValueOnce({ data, headers: {} });
    await expect(apiClient.downloadPresentation(jobId)).rejects.toThrow(/invalid PowerPoint/);
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });
});
