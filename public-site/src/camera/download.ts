/* The hand reader's files come from this site. A download can stop early and still report success, and the browser can
   keep that cut-off copy and hand it back on every later try, even after a reload. So each file is checked before it is
   used, and a copy that is not whole is fetched once more past the browser's cache, which also replaces the copy kept there. */

export const CUT_OFF = "Part of the hand reader did not download completely. Check the connection and try again.";

async function fetchBytes(url: string, cache: RequestCache): Promise<Uint8Array<ArrayBuffer>> {
  const response = await fetch(url, { cache });
  if (!response.ok) throw new Error(`Part of the hand reader did not download (${response.status}). Check the connection and try again.`);
  return new Uint8Array(await response.arrayBuffer());
}

/** The file at `url`, as `open` makes it. When `open` cannot use the bytes, they are fetched once more past the cache. */
export async function fetchWhole<T>(url: string, open: (bytes: Uint8Array<ArrayBuffer>) => T | Promise<T>): Promise<T> {
  const first = await fetchBytes(url, "default");
  try {
    return await open(first);
  } catch {
    // Cut off, in this download or in the copy the browser kept. The server's copy decides.
  }
  return open(await fetchBytes(url, "reload"));
}

/** The bytes, if they are a whole WebAssembly module. */
export function wholeWasm(bytes: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
  if (!WebAssembly.validate(bytes)) throw new Error(CUT_OFF);
  return bytes;
}

/** The bytes, if they are a whole zip archive, which is what a MediaPipe .task file is. A zip ends with a record that
 *  gives the length of a comment after it, so a cut-off one has no such record where it ends. */
export function wholeZip(bytes: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
  const END = 22;
  for (let at = bytes.length - END; at >= Math.max(0, bytes.length - END - 0xffff); at--) {
    if (bytes[at] === 0x50 && bytes[at + 1] === 0x4b && bytes[at + 2] === 0x05 && bytes[at + 3] === 0x06) {
      if (at + END + (bytes[at + 20] | (bytes[at + 21] << 8)) === bytes.length) return bytes;
      break;
    }
  }
  throw new Error(CUT_OFF);
}
