// @ts-check

import { copyText } from "./clipboard.js";

const EXPORTS = Object.freeze({
  joblib: Object.freeze({
    filename: "superglm_edited_model.joblib",
    description: "Python model",
    accept: Object.freeze({ "application/octet-stream": Object.freeze([".joblib"]) }),
  }),
  xlsx: Object.freeze({
    filename: "superglm_rating_tables.xlsx",
    description: "Excel rating workbook",
    accept: Object.freeze({
      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": Object.freeze([
        ".xlsx",
      ]),
    }),
  }),
  final: Object.freeze({
    filename: "superglm_final_model.joblib",
    description: "Final fit model",
    accept: Object.freeze({ "application/octet-stream": Object.freeze([".joblib"]) }),
  }),
  // The structural decisions alone, for superglm.read_structure (spec S1, S2).
  structure: Object.freeze({
    filename: "superglm_structure.json",
    description: "Structure (JSON)",
    accept: Object.freeze({ "application/json": Object.freeze([".json"]) }),
  }),
  // The model as code that refits it (model.to_python).
  python: Object.freeze({
    filename: "superglm_model.py",
    description: "Python code (.py)",
    accept: Object.freeze({ "text/x-python": Object.freeze([".py"]) }),
  }),
  // What model.report().save() writes.
  report: Object.freeze({
    filename: "superglm_report.html",
    description: "Model report (.html)",
    accept: Object.freeze({ "text/html": Object.freeze([".html"]) }),
  }),
});

/** @typedef {keyof typeof EXPORTS} ExportFormat */

/**
 * @typedef {object} ExportDialogNodes
 * @property {HTMLElement} action
 * @property {HTMLDialogElement} dialog
 * @property {HTMLElement} close
 * @property {HTMLInputElement[]} formatInputs
 * @property {HTMLInputElement} filename
 * @property {HTMLInputElement} directory
 * @property {HTMLButtonElement} download
 * @property {HTMLButtonElement} saveToKernel
 * @property {HTMLButtonElement|null} [openDirectory]
 * @property {HTMLElement} status
 * @property {HTMLElement|null} [pendingNote] says how many waiting changes the export leaves out
 * @property {HTMLButtonElement|null} [copy] copies the Python code; shown while it is chosen
 * @property {HTMLSelectElement|null} [clusters] the report's `clusters` argument, as JSON; shown while report is chosen
 */

/**
 * @typedef {object} ExportDialogContext
 * @property {{requestBlob:(path:string)=>Promise<Response>, postJSON:(path:string,payload:Record<string,unknown>)=>Promise<unknown>}} client
 * @property {ExportDialogNodes} nodes
 * @property {(blob:Blob, filename:string, metadata:{description:string,accept:Readonly<Record<string,readonly string[]>>})=>Promise<string|null>} saveBlobToFile
 * @property {()=>number} [pendingCount] how many structural changes wait for Refit
 */

/** @param {unknown} error */
function errorMessage(error) {
  return error instanceof Error ? error.message : String(error);
}

/** @param {string|null} disposition */
function filenameFromDisposition(disposition) {
  if (!disposition) return "";
  const encoded = disposition.match(/filename\*=UTF-8''([^;]+)/i);
  if (encoded) {
    try {
      return decodeURIComponent(encoded[1]);
    } catch {
      // Fall back to the ordinary filename or the requested name.
    }
  }
  const quoted = disposition.match(/filename="([^"]+)"/i);
  return quoted ? quoted[1] : "";
}

/** @param {unknown} value @returns {value is {path:string, columns?:string[]}} */
function hasPath(value) {
  return Boolean(value && typeof value === "object" && "path" in value &&
    typeof value.path === "string");
}

/** @param {unknown} value @returns {value is {validation_scope:string}} */
function hasValidationScope(value) {
  return Boolean(value && typeof value === "object" && "validation_scope" in value &&
    typeof value.validation_scope === "string");
}

/** @param {string} message @param {ExportFormat} format @param {string|null} validation */
function successMessage(message, format, validation) {
  if (format === "xlsx") return message;
  // What a structure file or the Python code leaves out.
  if (format === "structure" || format === "python") {
    return validation ? `${message}. ${validation}` : message;
  }
  if (validation === "artifact+predictions") {
    return `${message} Round-trip validated; predictions validated.`;
  }
  if (validation === "artifact") return `${message} Round-trip validated.`;
  return message;
}

/**
 * What the dialog says while changes wait: the export is the last refit.
 * @param {number} count
 */
export function pendingExportNote(count) {
  if (count <= 0) return "";
  return `${count} waiting ${count === 1 ? "change is" : "changes are"} not included. The export is the last refit.`;
}

/**
 * Bind the self-contained export dialog: the Python model, the Excel rating
 * workbook, the Final fit model, the structure file, the Python code and the model report.
 *
 * @param {ExportDialogContext} context
 */
export function bindExportDialog({ client, nodes, saveBlobToFile, pendingCount = () => 0 }) {
  let pending = false;

  /** @returns {ExportFormat} */
  function selectedFormat() {
    const value = nodes.formatInputs.find((input) => input.checked)?.value;
    return value && value in EXPORTS ? /** @type {ExportFormat} */ (value) : "joblib";
  }

  /**
   * Disable formats the session does not offer; each disabled card shows the reason in place of its subtitle.
   * @param {Record<string, string|null>} reasons keyed by `export_<format>`; null re-enables the card
   */
  function offer(reasons) {
    for (const input of nodes.formatInputs) {
      const reason = reasons[`export_${input.value}`];
      input.disabled = Boolean(reason);
      const said = input.closest("label")?.querySelector("small");
      if (said) said.dataset.offered ??= said.textContent ?? "";
      if (said) said.textContent = reason || said.dataset.offered || "";
    }
  }

  function normaliseFilename() {
    const format = selectedFormat();
    if (nodes.copy) nodes.copy.hidden = format !== "python";
    const clusters = nodes.clusters?.closest("label");
    if (clusters) clusters.hidden = format !== "report";
    const current = nodes.filename.value.trim();
    const wasDefault = Object.values(EXPORTS).some((entry) => entry.filename === current);
    const ending = EXPORTS[format].filename.replace(/^.*\./, ".");
    nodes.filename.value = !current || wasDefault ? EXPORTS[format].filename
      : current.replace(/\.(joblib|xlsx|json|py|html)$/i, "") + ending;
  }

  function requestedFilename() {
    const format = selectedFormat();
    const current = nodes.filename.value.trim();
    if (current) return current;
    nodes.filename.value = EXPORTS[format].filename;
    return nodes.filename.value;
  }

  /** @param {boolean} value */
  function setPending(value) {
    pending = value;
    nodes.download.disabled = value;
    nodes.saveToKernel.disabled = value;
    if (nodes.copy) nodes.copy.disabled = value;
    if (nodes.openDirectory) nodes.openDirectory.disabled = value;
  }

  /** @param {()=>Promise<void>} operation */
  async function run(operation) {
    if (pending) return;
    setPending(true);
    try {
      await operation();
    } catch (error) {
      nodes.status.textContent = errorMessage(error);
    } finally {
      setPending(false);
    }
  }

  async function openDialog() {
    if (!pending) nodes.status.textContent = "";
    if (nodes.pendingNote) {
      const note = pendingExportNote(pendingCount());
      nodes.pendingNote.textContent = note;
      nodes.pendingNote.hidden = note === "";
    }
    if (nodes.dialog.open) return;
    // Only here: a format turned off while Export is open stays chosen, and saving it is refused.
    const chosen = nodes.formatInputs.find((input) => input.checked);
    if (chosen?.disabled) nodes.formatInputs[0].click(); // The Python model, always offered.
    normaliseFilename();
    if (typeof nodes.dialog.showModal === "function") nodes.dialog.showModal();
    else nodes.dialog.setAttribute("open", "");
    if (nodes.directory.value) return;
    try {
      const payload = await client.postJSON("/save_directory", { path: "" });
      // A path typed while the default was on its way stays.
      if (!hasPath(payload)) return;
      if (!nodes.directory.value) nodes.directory.value = payload.path;
      const offered = nodes.clusters?.querySelector("optgroup");
      if (offered?.children.length) return; // Filling it again would lose the choice.
      offered?.append(...(payload.columns ?? []).map((name) => new Option(name, JSON.stringify(name))));
    } catch (error) {
      nodes.status.textContent = errorMessage(error);
    }
  }

  function closeDialog() {
    if (typeof nodes.dialog.close === "function") nodes.dialog.close();
    else nodes.dialog.removeAttribute("open");
  }

  async function downloadExport() {
    await run(async () => {
      const format = selectedFormat();
      const metadata = EXPORTS[format];
      const filename = requestedFilename();
      nodes.status.textContent = `Preparing ${metadata.description.toLowerCase()}...`;
      const query = `format=${encodeURIComponent(format)}&filename=${encodeURIComponent(filename)}`
        + (format === "report" ? `&clusters=${encodeURIComponent(nodes.clusters?.value ?? "null")}` : "");
      const response = await client.requestBlob(`/download_export?${query}`);
      const blob = await response.blob();
      const responseFilename =
        filenameFromDisposition(response.headers.get("content-disposition")) || filename;
      const message = await saveBlobToFile(blob, responseFilename, {
        description: metadata.description,
        accept: metadata.accept,
      });
      if (message === null) {
        nodes.status.textContent = "Download cancelled.";
        return;
      }
      nodes.status.textContent = successMessage(
        message,
        format,
        decodeURIComponent(response.headers.get("x-superglm-validation") ?? ""),
      );
    });
  }

  async function copyExport() {
    await run(async () => {
      nodes.status.textContent = "Preparing the Python code...";
      const response = await client.requestBlob("/download_export?format=python");
      const copied = await copyText(await response.text());
      const left = decodeURIComponent(response.headers.get("x-superglm-validation") ?? "");
      nodes.status.textContent = copied
        ? successMessage("Copied the Python code", "python", left)
        : "Copying was blocked here; download the file instead.";
    });
  }

  async function saveExport() {
    await run(async () => {
      const format = selectedFormat();
      const filename = requestedFilename();
      nodes.status.textContent = "Saving to kernel path...";
      const payload = await client.postJSON("/export_file", {
        format,
        directory: nodes.directory.value || ".",
        filename,
        ...(format === "report" ? { clusters: nodes.clusters?.value ?? "null" } : {}),
      });
      if (!hasPath(payload)) throw new Error("Export response did not include a saved path.");
      const validation = hasValidationScope(payload) ? payload.validation_scope : null;
      nodes.status.textContent = successMessage(`Saved ${payload.path}`, format, validation);
    });
  }

  async function openDirectory() {
    if (!nodes.openDirectory) return;
    await run(async () => {
      nodes.status.textContent = "Opening folder...";
      const payload = await client.postJSON("/open_directory", {
        path: nodes.directory.value || ".",
      });
      if (!hasPath(payload)) throw new Error("Folder response did not include a path.");
      nodes.status.textContent = `Opened ${payload.path}`;
    });
  }

  /** @type {Array<[HTMLElement,string,EventListener]>} */
  const listeners = [
    [nodes.action, "click", openDialog],
    [nodes.close, "click", closeDialog],
    [nodes.download, "click", downloadExport],
    [nodes.saveToKernel, "click", saveExport],
  ];
  if (nodes.openDirectory) listeners.push([nodes.openDirectory, "click", openDirectory]);
  if (nodes.copy) listeners.push([nodes.copy, "click", copyExport]);
  for (const input of nodes.formatInputs) listeners.push([input, "change", normaliseFilename]);
  for (const [node, event, listener] of listeners) node.addEventListener(event, listener);

  return {
    offer,
    destroy() {
      for (const [node, event, listener] of listeners) {
        node.removeEventListener(event, listener);
      }
    },
  };
}
