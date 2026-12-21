// The Smoothing panel of the Summary pane: the chart's term's fitted strengths, and what to
// hold or estimate at the next Refit.
import { escapeHTML } from "../format.js";

/** @typedef {import('../api/contracts.js').SmoothingComponent} SmoothingComponent */
/** @typedef {import('../api/contracts.js').TermPayload} TermPayload */

/** @param {number|null|undefined} value */
function smallNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? String(Number(value.toPrecision(5))) : "—";
}

/** @param {SmoothingComponent} part @param {boolean} multiple */
function componentRow(part, multiple) {
  const setting = part.pending || part;
  const name = part.component === "null" ? "Shrinkage" : part.component === "wiggle" ? "Wiggle" : part.component;
  const value = setting.value ?? part.value ?? "";
  return `<form class="smoothing-component" data-component="${escapeHTML(part.name)}"
      data-mode="${setting.mode}" data-value="${escapeHTML(String(value))}">
      <div class="smoothing-fitted">
        <span>${multiple ? `${escapeHTML(name)} λ` : "Fitted λ"}</span>
        <strong data-fitted-strength>${smallNumber(part.value)}</strong>
      </div>
      <div class="smoothing-fields">
        ${part.allow_auto ? `<label>Mode<select name="mode">
          <option value="auto"${setting.mode === "auto" ? " selected" : ""}>Auto (REML)</option>
          <option value="fixed"${setting.mode === "fixed" ? " selected" : ""}>Fixed</option>
        </select></label>` : ""}
        <label data-strength${setting.mode === "auto" ? " hidden" : ""}>λ
          <input name="strength" type="number" min="0" step="any" required value="${escapeHTML(String(value))}"
            aria-label="${multiple ? `λ · ${escapeHTML(name)}` : "λ"}">
        </label>
      </div>
      ${part.pending ? '<span class="smoothing-waiting">Waiting for Refit</span>' : ""}
    </form>`;
}

/** @param {HTMLElement|null} panel @param {string} name @param {TermPayload} term */
export function renderSmoothing(panel, name, term) {
  if (!panel) return;
  const parts = term.smoothing || [];
  panel.hidden = parts.length === 0;
  if (panel.hidden) return;
  const key = JSON.stringify([name, term.effective_df, parts]);
  if (panel.dataset.renderKey === key) return;
  panel.dataset.renderKey = key;
  panel.dataset.term = name;
  const wasOpen = Boolean(panel.querySelector("details[open]"));
  const rows = parts.map((part) => componentRow(part, parts.length > 1)).join("");
  panel.innerHTML = `<div class="smoothing-heading"><strong>Smoothing</strong>
    <span>EDF ${smallNumber(term.effective_df)}</span></div>${parts.length === 1 ? rows :
    `<details${wasOpen ? " open" : ""}><summary>Penalty components</summary>${rows}</details>`}`;
}

/** Show the strength's box while the mode is Fixed. @param {HTMLFormElement} form */
function showStrength(form) {
  const strength = /** @type {HTMLElement} */ (form.querySelector("[data-strength]"));
  const input = /** @type {HTMLInputElement} */ (strength.querySelector("input"));
  strength.hidden = /** @type {HTMLSelectElement|null} */ (form.querySelector('[name="mode"]'))?.value === "auto";
  input.disabled = strength.hidden;
  return input;
}

/**
 * @param {HTMLElement|null} panel
 * @param {(term:string, params:Record<string, unknown>) => Promise<boolean>} stage true once the
 *   change waits; one that was refused, or held behind another, puts the form back as it was
 */
export function bindSmoothing(panel, stage) {
  if (!panel) return;
  /** @param {HTMLFormElement} form */
  async function submit(form) {
    const mode = /** @type {HTMLSelectElement|null} */ (form.querySelector('[name="mode"]'))?.value || "fixed";
    const input = /** @type {HTMLInputElement} */ (form.querySelector('[name="strength"]'));
    const value = mode === "fixed" ? input.valueAsNumber : null;
    if (mode === "fixed" && !input.reportValidity()) return;
    if (mode === form.dataset.mode && (mode === "auto" || value === Number(form.dataset.value))) return;
    if (form.dataset.staging || !panel?.dataset.term) return;
    form.dataset.staging = "true";
    let staged = false;
    try {
      staged = await stage(panel.dataset.term, { component: form.dataset.component, mode, value });
    } finally {
      delete form.dataset.staging;
      if (!staged) {
        form.reset();
        showStrength(form);
      }
    }
  }
  panel.addEventListener("submit", (event) => {
    event.preventDefault();
    if (event.target instanceof HTMLFormElement) void submit(event.target);
  });
  panel.addEventListener("change", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLSelectElement || target instanceof HTMLInputElement) || !target.form) return;
    if (target instanceof HTMLSelectElement) {
      const input = showStrength(target.form);
      if (!input.disabled) {
        input.focus();
        input.select();
        return;
      }
    }
    void submit(target.form);
  });
}
