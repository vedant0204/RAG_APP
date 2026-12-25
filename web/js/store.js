// Keeps checks and company documents in this browser. Nothing is sent anywhere.
// If the browser does not allow storage, everything lives until the page closes.

const memory = { checks: new Map(), library: new Map() };

const database = new Promise((resolve) => {
  try {
    const request = indexedDB.open("mustmeet", 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("checks", { keyPath: "id" });
      request.result.createObjectStore("library", { keyPath: "name" });
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => resolve(null);
    request.onblocked = () => resolve(null);
  } catch {
    resolve(null);
  }
});

async function run(store, mode, work) {
  const db = await database;
  if (!db) return null;
  return new Promise((resolve) => {
    const action = db.transaction(store, mode);
    const request = work(action.objectStore(store));
    action.oncomplete = () => resolve(request.result);
    action.onerror = action.onabort = () => resolve(null);
  });
}

export async function readAll(store) {
  const saved = await run(store, "readonly", (table) => table.getAll());
  for (const item of saved || []) memory[store].set(item.id ?? item.name, item);
  return [...memory[store].values()];
}

export function save(store, item) {
  memory[store].set(item.id ?? item.name, item);
  return run(store, "readwrite", (table) => table.put(item));
}

export function remove(store, key) {
  memory[store].delete(key);
  return run(store, "readwrite", (table) => table.delete(key));
}
