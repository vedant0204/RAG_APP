// Starts a check. With "python -m mustmeet" the work happens in that program,
// otherwise in a worker in this browser. The rest of the app sees no difference.

let worker = null;
let server = null;

/** What this copy of the app can do. */
export async function findEngine() {
  if (["localhost", "127.0.0.1"].includes(location.hostname)) {
    try {
      const reply = await fetch("api/status");
      if (reply.ok) return (server = await reply.json());
    } catch {
      /* no local program behind this page */
    }
  }
  return null;
}

/** Load the browser engine early, so that the first check starts at once. */
export function warmUp() {
  if (!server && !worker) worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
}

const base64 = (bytes) => {
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
};

/**
 * Check files: [{name, bytes}], the document with the requirements first.
 * given: {title, deadline} for a document that does not say them, or {}.
 * Calls onProgress({message, done, total, review}). Returns {done, stop}.
 */
export function startCheck(files, engine, given, onProgress) {
  return server ? withServer(files, engine, given, onProgress) : withWorker(files, engine, given, onProgress);
}

function withWorker(files, engine, given, onProgress) {
  warmUp();
  const active = worker;
  let stop;
  const done = new Promise((resolve, reject) => {
    const end = (finish, value) => {
      if (value instanceof Error || engine.kind !== "quick") {
        active.terminate(); // frees the memory and forgets the key
        if (worker === active) worker = null;
      }
      finish(value);
    };
    stop = () => end(reject, new Error("stopped"));
    let last = null;
    active.onmessage = ({ data }) => {
      if (data.ready) return;
      if (data.error) return end(reject, new Error(data.error));
      last = data.review;
      onProgress(data);
      if (last.finished) end(resolve, last);
    };
    active.onerror = () => end(reject, new Error("The engine did not load. Reload the page and try again."));
  });
  active.postMessage({ files: files.map(({ name, bytes }) => [name, bytes]), engine, given });
  return { done, stop };
}

function withServer(files, engine, given, onProgress) {
  const control = new AbortController();
  const work = async () => {
    const reply = await fetch("api/check", {
      method: "POST",
      signal: control.signal,
      body: JSON.stringify({ engine: engine.kind, given, files: files.map(({ name, bytes }) => ({ name, data: base64(bytes) })) }),
    });
    if (!reply.ok) throw new Error("These files are too large together.");
    const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
    let text = "";
    let last = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      text += value;
      const lines = text.split("\n");
      text = lines.pop();
      for (const line of lines) {
        const step = JSON.parse(line);
        if (step.error) throw new Error(step.error);
        last = step.review;
        onProgress(step);
      }
    }
    if (!last?.finished) throw new Error("The check stopped before it was finished.");
    return last;
  };
  return {
    done: work().catch((error) => {
      throw error.name === "AbortError" ? new Error("stopped") : error;
    }),
    stop: () => control.abort(),
  };
}
