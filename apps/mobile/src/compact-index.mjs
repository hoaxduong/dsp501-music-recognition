const MAX_VOTES = 1_000_000;
const HEADER_SIZE = 24;
const OFFSET_SECONDS = 0.02;

export class CompactIndex {
  constructor(bytes) {
    this.data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const text = new TextDecoder();
    if (bytes.length < HEADER_SIZE || text.decode(bytes.subarray(0, 8)) !== "DSP501V1") {
      throw new Error("The recording index has an unsupported format.");
    }
    this.keyCount = this.data.getUint32(8, true);
    const postingCount = this.data.getUint32(12, true);
    const titleCount = this.data.getUint32(16, true);
    const titleBytes = this.data.getUint32(20, true);
    this.startsOffset = HEADER_SIZE + this.keyCount * 8;
    this.postingsOffset = this.startsOffset + (this.keyCount + 1) * 4;
    const titlesOffset = this.postingsOffset + postingCount * 4;
    if (titlesOffset + titleBytes !== bytes.length) {
      throw new Error("The recording index is incomplete.");
    }
    this.titles = JSON.parse(text.decode(bytes.subarray(titlesOffset)));
    if (titleCount < 2 || this.titles.length !== titleCount) {
      throw new Error("The recording index is missing titles.");
    }
  }

  findKey(digest) {
    const high = Number.parseInt(digest.slice(0, 8), 16);
    const low = Number.parseInt(digest.slice(8), 16);
    let left = 0;
    let right = this.keyCount;
    while (left < right) {
      const middle = Math.floor((left + right) / 2);
      const offset = HEADER_SIZE + 8 * middle;
      const delta = this.data.getUint32(offset + 4, true) - high
        || this.data.getUint32(offset, true) - low;
      if (delta === 0) return middle;
      if (delta < 0) left = middle + 1;
      else right = middle;
    }
    return -1;
  }

  recognize({ samples, pairs }) {
    const offsets = this.titles.map(() => new Map());
    let totalVotes = 0;
    for (const [digest, queryFrame] of pairs) {
      const key = this.findKey(digest);
      if (key === -1) continue;
      const address = this.startsOffset + key * 4;
      const first = this.data.getUint32(address, true);
      const end = this.data.getUint32(address + 4, true);
      totalVotes += end - first;
      if (totalVotes > MAX_VOTES) {
        throw new Error("This clip has too many repeated matches. Try a shorter clip.");
      }
      for (let i = first; i < end; i++) {
        const position = this.postingsOffset + i * 4;
        const recording = this.data.getUint16(position, true);
        const shift = this.data.getUint16(position + 2, true) - queryFrame;
        const histogram = offsets[recording];
        histogram.set(shift, (histogram.get(shift) ?? 0) + 1);
      }
    }

    const candidates = offsets.map((histogram, recording) => {
      let votes = 0;
      let centerVotes = 0;
      let offset = null;
      for (const [shift, hits] of histogram) {
        const score = hits + (histogram.get(shift - 1) ?? 0) + (histogram.get(shift + 1) ?? 0);
        if (score > votes || (score === votes && hits > centerVotes)) {
          votes = score;
          centerVotes = hits;
          offset = shift;
        }
      }
      return { key: recording, title: this.titles[recording], votes,
        seconds: offset === null ? null : Number((offset * OFFSET_SECONDS).toFixed(2)) };
    });
    candidates.sort((a, b) => b.votes - a.votes);
    const [best, runnerUp] = candidates;
    const accepted = best.votes >= Math.max(8, runnerUp.votes * 2);
    return {
      seconds: samples / 12000,
      tokens: pairs.length,
      match: accepted ? best : null,
      leadingVotes: best.votes,
      runnerUpVotes: runnerUp.votes,
    };
  }
}
