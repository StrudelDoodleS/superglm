// @ts-check

/**
 * Put `text` on the clipboard. Resolves to whether it got there: a page the
 * browser gives no clipboard, such as one served over plain http, says no.
 * @param {string} text
 * @returns {Promise<boolean>}
 */
export async function copyText(text) {
  try {
    await globalThis.navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}
