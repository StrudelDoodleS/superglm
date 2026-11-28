// @ts-check

import {
  CHECK_HELP,
  CONTROL_HELP,
  HELP_SECTIONS,
  OPERATION_HELP,
  STRUCTURE_HELP,
  TOOL_HELP,
} from "./help_content.js";

/**
 * Render the shared editor help catalog into the inspector Help pane. A check's entry ends with
 * its Reading guide link, which a click hands to `onGuide` with the check's name.
 *
 * @param {HTMLElement} root
 * @param {{onGuide?: (check: string) => void}} [options]
 */
export function renderHelpDrawer(root, { onGuide } = {}) {
  root.replaceChildren(...HELP_SECTIONS.map(sectionNode));
  if (!onGuide) return;
  root.addEventListener("click", (event) => {
    const link = event.target instanceof Element ? event.target.closest("[data-guide-open]") : null;
    if (link instanceof HTMLElement && link.dataset.guideOpen) onGuide(link.dataset.guideOpen);
  });
}

/** @param {import('./help_content.js').HelpSection} section @returns {HTMLElement} */
function sectionNode(section) {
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
    description.textContent = entry.body;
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
    term.textContent = item;
    list.append(term);
  }
  sectionElement.append(list);
  return sectionElement;
}
