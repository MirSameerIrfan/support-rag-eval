// The chat page: sends a question to /api/ask and shows the answer with its cited articles.

const conversation = document.getElementById("conversation");
const form = document.getElementById("ask");
const input = document.getElementById("question");
const send = document.getElementById("send");
const notice = document.getElementById("notice");
const exampleList = document.getElementById("example-list");

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (c) => ESCAPES[c]);

// Inline Markdown on text that is already escaped: code, links, citations like [2] or [1, 3], bold and italics.
function inline(text, sources) {
  const codes = [];
  text = text.replace(/`([^`]+)`/g, (_, code) => {
    codes.push(code);
    return `\u0000${codes.length - 1}\u0000`;
  });
  text = text.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_, label, url) => `<a href="${url}" target="_blank" rel="noopener">${label}</a>`,
  );
  text = text.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (whole, numbers) => {
    const links = numbers.split(",").map((n) => {
      const source = sources[Number(n.trim()) - 1];
      return source
        ? `<a class="cite" href="${escapeHtml(source.url)}" target="_blank" rel="noopener" title="${escapeHtml(source.title)}">${n.trim()}</a>`
        : "";
    });
    return links.some(Boolean) ? `<sup class="cites">${links.join("")}</sup>` : whole;
  });
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<em>$2</em>");
  return text.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
}

// Block Markdown: headings, numbered and bulleted lists (with one level of nesting), rules and paragraphs.
function markdown(text, sources) {
  let html = "";
  let list = null;
  let paragraph = [];
  const flush = () => {
    if (paragraph.length) html += `<p>${inline(paragraph.join(" "), sources)}</p>`;
    paragraph = [];
  };
  const closeList = () => {
    if (list) html += `</${list}>`;
    list = null;
  };
  for (const raw of escapeHtml(text).split("\n")) {
    const line = raw.trimEnd();
    const indented = /^\s{2,}/.test(raw);
    let match;
    if (!line.trim()) {
      flush();
      continue;
    }
    if ((match = line.match(/^\s*(#{1,6})\s+(.*)$/))) {
      flush();
      closeList();
      const level = Math.min(match[1].length + 2, 6);
      html += `<h${level}>${inline(match[2], sources)}</h${level}>`;
    } else if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      flush();
      closeList();
      html += "<hr>";
    } else if ((match = line.match(/^\s*[-*+]\s+(.*)$/))) {
      flush();
      const item = `<li>${inline(match[1], sources)}</li>`;
      if (indented && list) {
        // A sub-point under the last item.
        html = html.endsWith("</ul></li>")
          ? html.slice(0, -"</ul></li>".length) + `${item}</ul></li>`
          : html.slice(0, -"</li>".length) + `<ul>${item}</ul></li>`;
      } else {
        if (list !== "ul") {
          closeList();
          html += "<ul>";
          list = "ul";
        }
        html += item;
      }
    } else if ((match = line.match(/^\s*(\d+)[.)]\s+(.*)$/))) {
      flush();
      if (list !== "ol") {
        closeList();
        html += `<ol start="${Number(match[1])}">`;
        list = "ol";
      }
      html += `<li>${inline(match[2], sources)}</li>`;
    } else if (list && indented) {
      html = html.slice(0, -"</li>".length) + ` ${inline(line.trim(), sources)}</li>`;
    } else {
      closeList();
      paragraph.push(line.trim());
    }
  }
  flush();
  closeList();
  return html;
}

function scrollDown() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}

function addMessage(className, html) {
  const message = document.createElement("div");
  message.className = `message ${className}`;
  message.innerHTML = html;
  conversation.append(message);
  scrollDown();
  return message;
}

function sourceLink(source) {
  return `<a href="${escapeHtml(source.url)}" target="_blank" rel="noopener">${escapeHtml(source.title)}</a>`;
}

function renderAnswer(data) {
  const cited = data.sources.filter((source) => source.cited);
  const citedList = cited.length
    ? `<div class="sources"><h4>Sources</h4><ol>${cited
        .map((s) => `<li><span class="n">[${s.number}]</span>${sourceLink(s)}</li>`)
        .join("")}</ol></div>`
    : "";
  const searched = data.sources
    .map(
      (s) =>
        `<li class="${s.cited ? "cited" : "uncited"}"><span class="n">${s.number}.</span><span>${sourceLink(s)}${
          s.cited ? '<span class="badge">cited</span>' : ""
        }</span></li>`,
    )
    .join("");
  const meta =
    data.source === "example"
      ? "A saved answer from the final test, shown for free."
      : `Answered in ${data.seconds.toFixed(1)} seconds.`;
  return `<div class="answer">${markdown(data.answer, data.sources)}</div>${citedList}
    <details class="why"><summary>Why this answer? The ${data.sources.length} articles it was given</summary>
    <div class="sources"><ol>${searched}</ol></div></details>
    <p class="meta">${meta}</p>`;
}

function showNotice(text) {
  notice.textContent = text;
  notice.hidden = !text;
}

async function ask(question) {
  addMessage("you", escapeHtml(question));
  const pending = addMessage("bot pending", "Searching 6,221 articles and writing an answer, which takes about 8 seconds");
  send.disabled = true;
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json().catch(() => ({}));
    pending.classList.remove("pending");
    if (!response.ok) {
      pending.classList.add("error");
      pending.textContent = data.detail || "Something went wrong. Please try again.";
    } else if (data.paused) {
      pending.textContent = data.message;
      showNotice(data.message);
    } else {
      pending.innerHTML = renderAnswer(data);
    }
  } catch {
    pending.classList.remove("pending");
    pending.classList.add("error");
    pending.textContent = "Couldn't reach the demo. Check your connection and try again.";
  } finally {
    send.disabled = false;
    scrollDown();
  }
}

async function loadStatus() {
  try {
    const status = await (await fetch("/api/status")).json();
    exampleList.innerHTML = "";
    for (const question of status.examples) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = question;
      chip.addEventListener("click", () => ask(question));
      exampleList.append(chip);
    }
    if (status.mode === "replay") {
      showNotice("Live answers are paused, so only the example questions work for now.");
    } else if (status.mode === "off") {
      showNotice("The demo is switched off for now.");
      input.disabled = true;
      send.disabled = true;
    }
  } catch {
    showNotice("Couldn't reach the demo. Check your connection and refresh the page.");
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || send.disabled) return;
  input.value = "";
  input.style.height = "";
  ask(question);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
});

loadStatus();
