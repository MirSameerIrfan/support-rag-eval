// The chat page: sends a question to /api/ask and shows the answer with its cited articles.

const conversation = document.getElementById("conversation");
const form = document.getElementById("ask");
const input = document.getElementById("question");
const send = document.getElementById("send");
const notice = document.getElementById("notice");
const exampleList = document.getElementById("example-list");
const startOver = document.getElementById("start-over");

// The conversation so far, sent with each follow-up. It lives only in this page: the server keeps none of it.
let history = [];
let conversationNumber = 0; // so an answer still being written when the visitor starts over is dropped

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

// Whether the reader is at the end of the page, so a growing answer should keep it in view. Someone who has scrolled up
// to read is left where they are.
function atEnd() {
  return window.innerHeight + window.scrollY >= document.body.scrollHeight - 120;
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
  const rating = data.reference
    ? `<p class="rating"><span>Was this helpful?</span>
        <button type="button" data-helpful="true">Yes</button>
        <button type="button" data-helpful="false">No</button></p>`
    : "";
  return `<div class="answer">${markdown(data.answer, data.sources)}</div>${citedList}
    <details class="why"><summary>Why this answer? The ${data.sources.length} articles it was given</summary>
    <div class="sources"><ol>${searched}</ol></div></details>
    <p class="meta">${meta}</p>${rating}`;
}

// The Yes and No buttons send only the answer's reference, never its text.
function listenForRating(message, reference) {
  const rating = message.querySelector(".rating");
  rating?.addEventListener("click", async (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    rating.querySelectorAll("button").forEach((b) => (b.disabled = true));
    let thanks = "Thanks for telling us.";
    try {
      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reference, helpful: button.dataset.helpful === "true" }),
      });
      if (!response.ok) thanks = "That answer can't be rated any more.";
    } catch {
      thanks = "Couldn't send that. Check your connection.";
    }
    rating.setAttribute("role", "status");
    rating.textContent = thanks;
  });
}

// The objects in a streamed response, one per line.
async function* readLines(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    rest += decoder.decode(value, { stream: !done });
    const lines = rest.split("\n");
    rest = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
    if (done) return;
  }
}

function showNotice(text) {
  notice.textContent = text;
  notice.hidden = !text;
}

// The finished response, however it came. A new answer is shown as it's written.
async function receive(response, message) {
  if (!response.headers.get("Content-Type")?.includes("ndjson")) {
    const data = await response.json().catch(() => ({}));
    return response.ok ? data : { error: data.detail || "Something went wrong. Please try again." };
  }
  let sources = [];
  let text = "";
  for await (const part of readLines(response)) {
    if (part.type === "sources") {
      sources = part.sources;
      message.textContent = `Reading ${sources.length} articles, starting with “${sources[0].title}”`;
    } else if (part.type === "text") {
      text += part.text;
      const following = atEnd();
      message.classList.remove("pending");
      message.innerHTML = `<div class="answer">${markdown(text, sources)}</div>`;
      if (following) window.scrollTo({ top: document.body.scrollHeight });
    } else if (part.type === "error") {
      return { error: part.detail };
    } else if (part.type === "done") {
      return part;
    }
  }
  return { error: "The answer was cut off. Please try again." };
}

async function ask(question) {
  const asked = conversationNumber;
  addMessage("you", escapeHtml(question));
  const message = addMessage("bot pending", "Searching 6,221 articles");
  message.setAttribute("aria-busy", "true"); // screen readers wait for the whole answer
  send.disabled = true;
  startOver.hidden = false;
  let data;
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history, stream: true }),
    });
    data = await receive(response, message);
  } catch {
    data = { error: "Couldn't reach the demo. Check your connection and try again." };
  }
  if (asked !== conversationNumber) return;
  const following = atEnd();
  message.classList.remove("pending");
  if (data.error) {
    message.classList.add("error");
    message.textContent = data.error;
  } else if (data.paused || data.blocked) {
    message.textContent = data.message;
    if (data.paused) showNotice(data.message);
  } else {
    message.innerHTML = renderAnswer(data);
    listenForRating(message, data.reference);
    history = [...history, { question, answer: data.answer }].slice(-2); // the server reads the last two
  }
  message.removeAttribute("aria-busy");
  send.disabled = false;
  if (following) scrollDown();
}

startOver.addEventListener("click", () => {
  history = [];
  conversationNumber += 1;
  conversation.innerHTML = "";
  startOver.hidden = true;
  send.disabled = input.disabled;
  input.focus();
});

async function loadStatus() {
  try {
    const status = await (await fetch("/api/status")).json();
    exampleList.innerHTML = "";
    for (const question of status.examples) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = question;
      chip.addEventListener("click", () => {
        if (!send.disabled) ask(question);
      });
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
