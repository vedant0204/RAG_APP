// Runs the Python package mustmeet inside the browser, away from the page, so
// that the page stays smooth. The files never leave this worker unless the
// person chose an AI model that needs them.
import { loadPyodide } from "../engine/pyodide.mjs";
import { zip } from "./zip.js";

const engine = new URL("../engine/", import.meta.url).href;

// One JSON request that Python can wait for. Allowed in a worker, not on a page.
function post(url, body, headers) {
  const request = new XMLHttpRequest();
  request.open("POST", url, false);
  for (const [name, value] of Object.entries(JSON.parse(headers))) request.setRequestHeader(name, value);
  try {
    request.send(body);
  } catch {
    return JSON.stringify([0, null]);
  }
  let reply = {};
  try {
    reply = JSON.parse(request.responseText);
  } catch {
    /* an error page, for example */
  }
  return JSON.stringify([request.status, reply]);
}

const ready = (async () => {
  const reply = await fetch(`${engine}python.json`);
  if (!reply.ok) throw new Error("engine");
  // Python wants its modules in one zip file. The website holds them as text.
  const modules = URL.createObjectURL(new Blob([zip(await reply.json())]));
  const python = await loadPyodide({ indexURL: engine, stdLibURL: modules });
  URL.revokeObjectURL(modules);
  python.registerJsModule("page", { post, send: (text) => postMessage(JSON.parse(text)) });
  await python.runPythonAsync(`
import json
import page
from mustmeet.documents import DocumentError
from mustmeet.llm import GoogleModel, LLMError, OllamaModel
from mustmeet.review import run_quick, run_review
from mustmeet.search import WordIndex

def post(url, body, headers):
    status, reply = json.loads(page.post(url, json.dumps(body), json.dumps(headers)))
    if not status:
        raise ConnectionError(url)
    return status, reply

def tell(review, message, done, total):
    page.send(json.dumps({"message": message, "done": done, "total": total, "review": review.to_dict()}))

def check(files, engine, given):
    tender, *company = [(name, bytes(data)) for name, data in files.to_py()]
    engine, given = engine.to_py(), given.to_py()
    try:
        if engine["kind"] == "quick":
            return tell(run_quick(tender, company, given), "Done", 1, 1)
        if engine["kind"] == "google":
            model = GoogleModel(engine["model"], engine["key"], post)
        else:
            model = OllamaModel(engine["model"], engine["url"], post)
        for step in run_review(tender, company, model, WordIndex, given=given):
            tell(step.review, step.message, step.done, step.total)
    except (DocumentError, LLMError) as error:
        page.send(json.dumps({"error": str(error)}))
`);
  return python.globals.get("check");
})();

ready.then(() => postMessage({ ready: true }), () => postMessage({ error: "The engine did not load. Reload the page and try again." }));

onmessage = async ({ data }) => {
  const check = await ready;
  try {
    check(data.files, data.engine, data.given);
  } catch (error) {
    console.error(error);
    postMessage({ error: "Something went wrong while reading these files. Try them one by one." });
  }
};
