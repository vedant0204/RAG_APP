// A zip file made from text files, without compression.

const TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let bit = 0; bit < 8; bit++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1;
  return n;
});

function checksum(bytes) {
  let sum = ~0;
  for (const byte of bytes) sum = (sum >>> 8) ^ TABLE[(sum ^ byte) & 255];
  return ~sum >>> 0;
}

/** @param {Record<string, string>} files name and text of each file */
export function zip(files) {
  const encoder = new TextEncoder();
  const parts = [];
  const index = [];
  let position = 0;
  // Numbers are written as [value, bytes], lowest byte first.
  const numbers = (...fields) => Uint8Array.from(fields.flatMap(([value, size]) => Array.from({ length: size }, (_, n) => (value >>> (8 * n)) & 255)));
  for (const [name, text] of Object.entries(files)) {
    const title = encoder.encode(name);
    const body = encoder.encode(text);
    // Version, flags (names are UTF-8), no compression, 1 January 1980, checksum and sizes.
    const about = [[20, 2], [0x800, 2], [0, 2], [0, 2], [33, 2], [checksum(body), 4], [body.length, 4], [body.length, 4], [title.length, 2], [0, 2]];
    index.push(numbers([0x02014b50, 4], [20, 2], ...about, [0, 2], [0, 2], [0, 2], [0, 4], [position, 4]), title);
    const head = numbers([0x04034b50, 4], ...about);
    parts.push(head, title, body);
    position += head.length + title.length + body.length;
  }
  const count = Object.keys(files).length;
  const size = index.reduce((sum, piece) => sum + piece.length, 0);
  const end = numbers([0x06054b50, 4], [0, 2], [0, 2], [count, 2], [count, 2], [size, 4], [position, 4], [0, 2]);
  const all = new Uint8Array(position + size + end.length);
  let at = 0;
  for (const piece of [...parts, ...index, end]) {
    all.set(piece, at);
    at += piece.length;
  }
  return all;
}
