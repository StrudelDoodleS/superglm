/* Interactive ring overlays and note-to-ring linking for model-checking guides.
 *
 * Each marked chart is a `.sg-marked[data-marked-chart]` container carrying:
 *   - `.sg-marked__overlay`: an empty <svg> layered over the figure image;
 *   - `.sg-marked__notes`: an <ol> whose numbered `<li class="sg-marked__item">`
 *     notes are rendered unconditionally in the page HTML so they stay readable
 *     even when JavaScript is disabled or this script fails to load;
 *   - `script.sg-marked__data[type="application/json"]`: `{width, height, rings}`.
 *
 * After initialising cleanly, this script draws the SVG rings and badges,
 * links hover/focus/click between each ring and its existing note in place,
 * and marks the container with `data-marked-ready="true"`. It never removes
 * or hides pre-rendered notes.
 *
 * Ring colours live in `custom.css` under `html[data-theme="light"]` and
 * `html[data-theme="dark"]`: red (`problem`) only for a real model defect,
 * green (`fine`), black (`note`), grey (`ignore`).
 */
(function () {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";
  var LABELS = {
    problem: "problem",
    fine: "fine",
    note: "note",
    ignore: "ignore",
  };

  function svgEl(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        node.setAttribute(key, String(attrs[key]));
      });
    }
    return node;
  }

  function buildFallbackItem(id, kind, label, ring) {
    var li = document.createElement("li");
    li.className = "sg-marked__item";
    li.setAttribute("data-kind", kind);
    li.setAttribute("data-ring-id", String(id));

    var dot = document.createElement("span");
    dot.className = "sg-marked__dot";
    dot.setAttribute("aria-hidden", "true");
    dot.textContent = String(id);

    var copy = document.createElement("div");
    copy.className = "sg-marked__copy";

    var head = document.createElement("div");
    head.className = "sg-marked__head";

    var title = document.createElement("strong");
    title.textContent = ring.title || "";

    var tag = document.createElement("span");
    tag.className = "sg-marked__tag";
    tag.textContent = label;

    head.appendChild(title);
    head.appendChild(tag);

    var body = document.createElement("p");
    body.textContent = ring.body || "";

    copy.appendChild(head);
    copy.appendChild(body);
    li.appendChild(dot);
    li.appendChild(copy);
    return li;
  }

  function mountMarkedChart(root) {
    if (root.getAttribute("data-marked-ready") === "true") {
      return;
    }
    var dataNode = root.querySelector("script.sg-marked__data");
    var overlay = root.querySelector("svg.sg-marked__overlay");
    var notesList = root.querySelector("ol.sg-marked__notes");
    if (!dataNode || !overlay || !notesList) {
      return;
    }

    var payload;
    try {
      payload = JSON.parse(dataNode.textContent || "");
    } catch (_err) {
      return;
    }
    if (!payload || !Array.isArray(payload.rings)) {
      return;
    }

    var width = Number(payload.width) || 1440;
    var height = Number(payload.height) || 960;
    var badgeRadius = Math.max(18, Math.min(28, Math.round(width * 0.018)));
    var fontSize = Math.round(badgeRadius * 1.25);

    overlay.setAttribute("viewBox", "0 0 " + width + " " + height);
    overlay.setAttribute("preserveAspectRatio", "none");
    while (overlay.firstChild) {
      overlay.removeChild(overlay.firstChild);
    }

    var existingById = Object.create(null);
    var existingItems = notesList.querySelectorAll("li.sg-marked__item");
    for (var k = 0; k < existingItems.length; k += 1) {
      var existing = existingItems[k];
      var existingId = existing.getAttribute("data-ring-id");
      if (existingId !== null && existingId !== "") {
        existingById[existingId] = existing;
      }
    }

    var entries = [];
    var pinnedIndex = -1;

    payload.rings.forEach(function (ring, idx) {
      var kind = LABELS[ring.kind] ? ring.kind : "note";
      var label = LABELS[kind];
      var id = ring.id !== undefined ? ring.id : idx + 1;
      var rotation = Number(ring.r) || 0;
      var transform = rotation
        ? "rotate(" + rotation + " " + ring.cx + " " + ring.cy + ")"
        : "";

      var group = svgEl("g", {
        class: "sg-marked__group sg-marked__group--" + kind,
        "data-kind": kind,
        "data-ring-id": id,
      });

      var haloAttrs = {
        class: "sg-marked__halo",
        cx: ring.cx,
        cy: ring.cy,
        rx: ring.rx,
        ry: ring.ry,
      };
      var ellipseAttrs = {
        class: "sg-marked__ring sg-marked__ring--" + kind,
        cx: ring.cx,
        cy: ring.cy,
        rx: ring.rx,
        ry: ring.ry,
      };
      if (transform) {
        haloAttrs.transform = transform;
        ellipseAttrs.transform = transform;
      }

      var halo = svgEl("ellipse", haloAttrs);
      var ellipse = svgEl("ellipse", ellipseAttrs);

      var badge = svgEl("g", {
        class: "sg-marked__badge sg-marked__badge--" + kind,
      });
      badge.appendChild(
        svgEl("circle", {
          cx: ring.bx,
          cy: ring.by,
          r: badgeRadius,
        })
      );
      var badgeText = svgEl("text", {
        x: ring.bx,
        y: ring.by,
        "font-size": fontSize,
      });
      badgeText.textContent = String(id);
      badge.appendChild(badgeText);

      group.appendChild(halo);
      group.appendChild(ellipse);
      group.appendChild(badge);
      overlay.appendChild(group);

      var li = existingById[String(id)] || null;
      if (!li && (ring.title || ring.body)) {
        li = buildFallbackItem(id, kind, label, ring);
        notesList.appendChild(li);
      }
      if (li) {
        li.setAttribute("tabindex", "0");
      }

      entries.push({ group: group, li: li });
    });

    function setActive(activeIdx) {
      var hasActive = activeIdx >= 0;
      entries.forEach(function (entry, i) {
        var on = i === activeIdx;
        entry.group.classList.toggle("is-active", on);
        entry.group.classList.toggle("is-dimmed", hasActive && !on);
        if (entry.li) {
          entry.li.classList.toggle("is-active", on);
        }
      });
    }

    entries.forEach(function (entry, idx) {
      if (entry.li) {
        entry.li.addEventListener("mouseenter", function () {
          setActive(idx);
        });
        entry.li.addEventListener("focus", function () {
          setActive(idx);
        });
        entry.li.addEventListener("blur", function () {
          setActive(pinnedIndex);
        });
        entry.li.addEventListener("click", function () {
          pinnedIndex = pinnedIndex === idx ? -1 : idx;
          setActive(pinnedIndex);
        });
        entry.li.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            pinnedIndex = pinnedIndex === idx ? -1 : idx;
            setActive(pinnedIndex);
          } else if (ev.key === "Escape") {
            pinnedIndex = -1;
            setActive(-1);
          }
        });
      }

      entry.group.addEventListener("mouseenter", function () {
        setActive(idx);
      });
      entry.group.addEventListener("click", function () {
        pinnedIndex = pinnedIndex === idx ? -1 : idx;
        setActive(pinnedIndex);
      });
    });

    notesList.addEventListener("mouseleave", function () {
      setActive(pinnedIndex);
    });
    overlay.addEventListener("mouseleave", function () {
      setActive(pinnedIndex);
    });

    root.setAttribute("data-marked-ready", "true");
  }

  function initAll() {
    var nodes = document.querySelectorAll(".sg-marked[data-marked-chart]");
    nodes.forEach(mountMarkedChart);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
})();
