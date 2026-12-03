import { sha256 } from "@noble/hashes/sha2.js";
import { decodeLocally, fingerprintQuery } from "../../../prototypes/browser_fingerprint.mjs";
import { CompactIndex } from "./compact-index.mjs";

function send(type, data = {}) {
  window.ReactNativeWebView.postMessage(JSON.stringify({ type, ...data }));
}

let transfer;
let index;

window.dspBegin = (kind, size) => {
  transfer = { kind, bytes: new Uint8Array(size), written: 0 };
};

window.dspAppend = chunk => {
  const decoded = atob(chunk);
  const { bytes, written } = transfer;
  for (let i = 0; i < decoded.length; i++) bytes[written + i] = decoded.charCodeAt(i);
  transfer.written += decoded.length;
};

window.dspFinish = async () => {
  try {
    const { kind, bytes, written } = transfer;
    transfer = undefined;
    if (written !== bytes.length) throw new Error("The audio engine received an incomplete file.");
    if (kind === "index") {
      index = new CompactIndex(bytes);
      send("ready", { recordings: index.titles.length });
      return;
    }
    const wave = await decodeLocally(new Blob([bytes]));
    const query = await fingerprintQuery(wave, undefined, sha256);
    send("result", { result: index.recognize(query) });
  } catch (error) {
    send("error", {
      message: error instanceof DOMException
        ? "Could not decode this audio format. Try a WAV or MP3 file."
        : error.message,
    });
  }
};

send("boot");
