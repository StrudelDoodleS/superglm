// @ts-check

import {
  CHECK_HELP,
  CONTROL_HELP,
  HELP_SECTIONS,
  OPERATION_HELP,
  SPLICE_HELP_WORDING,
  STRUCTURE_HELP,
  TOOL_HELP,
} from "./help_content.js";

/** @type {Readonly<Record<string, string>>} */
const AS_WRITTEN = Object.freeze({});

/**
 * Render the shared editor help catalog into the inspector Help pane. A check's entry ends with
 * its Reading guide link, which a click hands to `onGuide` with the check's name.
 *
 * @param {HTMLElement} root
 * @param {{onGuide?: (check: string) => void, splice?: boolean}} [options]
 */
export function renderHelpDrawer(root, { onGuide, splice = false } = {}) {
  fillHelpDrawer(root, splice);
  if (!onGuide) return;
  root.addEventListener("click", (event) => {
    const link = event.target instanceof Element ? event.target.closest("[data-guide-open]") : null;
    if (link instanceof HTMLElement && link.dataset.guideOpen) onGuide(link.dataset.guideOpen);
  });
}

/**
 * Fill the Help pane with the catalog, a splice session's in its own wording
 * (`SPLICE_HELP_WORDING`), which speaks of rows where others speak of exposure.
 * @param {HTMLElement} root @param {boolean} splice
 */
export function fillHelpDrawer(root, splice) {
  const wording = splice ? SPLICE_HELP_WORDING : AS_WRITTEN;
  root.replaceChildren(...HELP_SECTIONS.map((section) => sectionNode(section, wording)));
}

/**
 * @param {import('./help_content.js').HelpSection} section
 * @param {Readonly<Record<string, string>>} wording
 * @returns {HTMLElement}
 */
function sectionNode(section, wording) {
  const sectionElement = document.createElement("section");
  sectionElement.className = "help-section";

  const heading = document.createElement("h3");
  heading.textContent = section.title;
  sectionElement.append(heading);

  const list = document.createElement("dl");
  for (const key of section.keys || []) {
    const entry = TOOL_HELP[key] || OPERATION_HELP[key] || STRUCTURE_HELP[key] || CHECK_HELP[key] || CONTROL_HELP[key];
    if (!entry) continue;
    const term = document.createElement("dt");
    term.textContent = entry.shortcut ? `${entry.title} (${entry.shortcut})` : entry.title;
    const description = document.createElement("dd");
    description.textContent = wording[entry.body] ?? entry.body;
    if (entry.guide) {
      const link = document.createElement("button");
      link.type = "button";
      link.className = "help-guide-link";
      link.dataset.guideOpen = entry.guide;
      link.textContent = "Reading guide";
      description.append(" ", link);
    }
    list.append(term, description);
  }
  for (const item of section.items || []) {
    const term = document.createElement("dt");
    term.textContent = wording[item] ?? item;
    list.append(term);
  }
  sectionElement.append(list);
  return sectionElement;
}
