// @ts-nocheck
// A small DOM for drawing Explain in node: elements with attributes, children, text, classes,
// listeners and the simple selectors the panel queries (tag, .class, [attr] and [attr="value"],
// joined by spaces). `installRiskDom` puts it on globalThis and returns a function that takes
// it off again.

class FakeNode {
  constructor(nodeType, nodeName) {
    this.nodeType = nodeType;
    this.nodeName = nodeName;
    this.parentNode = null;
    this.childNodes = [];
    this.ownerDocument = null;
  }

  get parentElement() {
    return this.parentNode instanceof FakeElement ? this.parentNode : null;
  }

  get firstChild() {
    return this.childNodes[0] ?? null;
  }

  get nextSibling() {
    const siblings = this.parentNode?.childNodes ?? [];
    return siblings[siblings.indexOf(this) + 1] ?? null;
  }
}

class FakeText extends FakeNode {
  constructor(value) {
    super(3, "#text");
    this.nodeValue = value;
  }

  get textContent() {
    return this.nodeValue;
  }
}

export class FakeElement extends FakeNode {
  constructor(tag) {
    super(1, tag.toUpperCase());
    this.tagName = tag.toLowerCase();
    this.attrs = new Map();
    this.listeners = new Map();
    this.style = {};
    const element = this;
    this.classList = {
      add: (...names) => names.forEach((name) => element.classList.toggle(name, true)),
      remove: (...names) => names.forEach((name) => element.classList.toggle(name, false)),
      contains: (name) => element.classNames().includes(name),
      toggle(name, force) {
        const names = element.classNames().filter((n) => n !== name);
        const on = force ?? !element.classList.contains(name);
        element.setAttribute("class", (on ? [...names, name] : names).join(" "));
        return on;
      },
    };
    this.dataset = new Proxy({}, {
      get: (_, key) => element.getAttribute(`data-${String(key).replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`) ?? undefined,
    });
  }

  classNames() {
    return (this.getAttribute("class") ?? "").split(/\s+/).filter(Boolean);
  }

  get className() { return this.getAttribute("class") ?? ""; }
  set className(value) { this.setAttribute("class", value); }

  setAttribute(name, value) { this.attrs.set(name, String(value)); }
  getAttribute(name) { return this.attrs.has(name) ? this.attrs.get(name) : null; }
  hasAttribute(name) { return this.attrs.has(name); }
  removeAttribute(name) { this.attrs.delete(name); }
  getAttributeNames() { return [...this.attrs.keys()]; }
  get attributes() { return { length: this.attrs.size }; }
  toggleAttribute(name, force) {
    const on = force ?? !this.hasAttribute(name);
    if (on) this.setAttribute(name, "");
    else this.removeAttribute(name);
    return on;
  }

  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(value) { this.toggleAttribute("hidden", Boolean(value)); }
  get title() { return this.getAttribute("title") ?? ""; }
  set title(value) { this.setAttribute("title", value); }

  get textContent() { return this.childNodes.map((node) => node.textContent).join(""); }
  set textContent(value) {
    this.replaceChildren();
    if (value !== "") this.appendChild(new FakeText(String(value)));
  }

  appendChild(node) {
    node.parentNode?.removeChild(node);
    node.parentNode = this;
    node.ownerDocument = this.ownerDocument;
    this.childNodes.push(node);
    return node;
  }

  append(...nodes) {
    for (const node of nodes) this.appendChild(typeof node === "string" ? new FakeText(node) : node);
  }

  remove() {
    this.parentNode?.removeChild(this);
  }

  /** Every letter is as wide as this. */
  getComputedTextLength() {
    return 6.6 * this.textContent.length;
  }

  removeChild(node) {
    this.childNodes.splice(this.childNodes.indexOf(node), 1);
    node.parentNode = null;
    return node;
  }

  replaceChild(next, old) {
    next.parentNode?.removeChild(next);
    this.childNodes[this.childNodes.indexOf(old)] = next;
    next.parentNode = this;
    old.parentNode = null;
    return old;
  }

  replaceChildren(...nodes) {
    for (const node of [...this.childNodes]) this.removeChild(node);
    this.append(...nodes);
  }

  get children() { return this.childNodes.filter((node) => node instanceof FakeElement); }

  addEventListener(type, listener) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]);
  }

  /** Runs this element's listeners, then its ancestors', for `type`. */
  dispatch(type, init = {}) {
    const event = { type, target: this, ...init };
    for (let node = this; node; node = node.parentNode) {
      for (const listener of node.listeners?.get(type) ?? []) listener(event);
    }
  }

  focus() { if (this.ownerDocument) this.ownerDocument.activeElement = this; }
  blur() { if (this.ownerDocument?.activeElement === this) this.ownerDocument.activeElement = null; }

  /** Every element under this one, depth first. */
  *descendants() {
    for (const child of this.children) {
      yield child;
      yield* child.descendants();
    }
  }

  matches(selector) {
    const parts = selector.trim().split(/\s+/);
    if (!matchesOne(this, parts[parts.length - 1])) return false;
    let node = this.parentElement;
    for (let i = parts.length - 2; i >= 0; i -= 1) {
      while (node && !matchesOne(node, parts[i])) node = node.parentElement;
      if (!node) return false;
      node = node.parentElement;
    }
    return true;
  }

  closest(selector) {
    for (let node = this; node; node = node.parentElement) if (node.matches(selector)) return node;
    return null;
  }

  querySelectorAll(selector) { return [...this.descendants()].filter((node) => node.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 0, height: 0 }; }
  get clientWidth() { return 0; }
  get clientHeight() { return 0; }
}

/** @param {FakeElement} node @param {string} simple tag, .class and [attr] or [attr="v"] parts */
function matchesOne(node, simple) {
  const tag = /^[a-z][\w-]*/i.exec(simple)?.[0];
  if (tag && node.tagName !== tag.toLowerCase()) return false;
  for (const [, name] of simple.matchAll(/\.([\w-]+)/g)) if (!node.classNames().includes(name)) return false;
  for (const [, name, value] of simple.matchAll(/\[([\w-]+)(?:="([^"]*)")?\]/g)) {
    if (!node.hasAttribute(name) || (value !== undefined && node.getAttribute(name) !== value)) return false;
  }
  return true;
}

class FakeInput extends FakeElement { constructor() { super("input"); this.value = ""; this.disabled = false; } }
class FakeSelect extends FakeElement { constructor() { super("select"); this.value = ""; } }
class FakeButton extends FakeElement { constructor() { super("button"); this.disabled = false; } }

/**
 * Puts the fake DOM on globalThis.
 * @returns {{document: any, root: FakeElement, restore: () => void}}
 */
export function installRiskDom() {
  const names = ["document", "Element", "HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLButtonElement", "CSS"];
  const saved = Object.fromEntries(names.map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]));
  const document = {
    activeElement: null,
    createElement(tag) {
      const node = tag === "input" ? new FakeInput() : tag === "select" ? new FakeSelect() : tag === "button" ? new FakeButton() : new FakeElement(tag);
      node.ownerDocument = document;
      return node;
    },
    createElementNS(_, tag) {
      const node = new FakeElement(tag);
      node.ownerDocument = document;
      return node;
    },
  };
  Object.assign(globalThis, {
    document, Element: FakeElement, HTMLElement: FakeElement, HTMLInputElement: FakeInput,
    HTMLSelectElement: FakeSelect, HTMLButtonElement: FakeButton, CSS: { escape: (text) => String(text) },
  });
  const root = document.createElement("div");
  return {
    document,
    root,
    restore() {
      for (const name of names) {
        if (saved[name]) Object.defineProperty(globalThis, name, saved[name]);
        else delete globalThis[name];
      }
    },
  };
}

/**
 * Every word the element shows: its text, and its title and aria-label attributes and those of
 * every element under it, hidden ones left out.
 * @param {FakeElement} root @returns {string[]}
 */
export function shownWords(root) {
  if (root.hidden) return [];
  const own = ["title", "aria-label"].map((name) => root.getAttribute(name)).filter((value) => value);
  const text = root.childNodes.filter((node) => node instanceof FakeText).map((node) => node.nodeValue);
  return [...own, ...text, ...root.children.flatMap(shownWords)];
}
