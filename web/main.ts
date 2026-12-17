import "./style.css";
import type { Reply, Request } from "./worker";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const prompt = $<HTMLTextAreaElement>("prompt");
const temperature = $<HTMLInputElement>("temperature");
const length = $<HTMLInputElement>("length");
const showTokens = $<HTMLInputElement>("show-tokens");
const generateButton = $<HTMLButtonElement>("generate");
const stopButton = $<HTMLButtonElement>("stop");
const output = $<HTMLDivElement>("output");
const status = $<HTMLParagraphElement>("status");
const candidates = $<HTMLOListElement>("candidates");

const PRESETS = ["ROMEO:\n", "JULIET:\n", "KING RICHARD III:\n", "First Citizen:\n", "To be, or not"];
for (const text of PRESETS) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.textContent = text.trim();
  chip.addEventListener("click", () => {
    prompt.value = text;
    prompt.focus();
  });
  $("chips").append(chip);
}

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const send = (request: Request) => worker.postMessage(request);
send({ type: "load", url: new URL("lii.bin", document.baseURI).href });

let busy = false;
let tokenCount = 0;
function setBusy(value: boolean): void {
  busy = value;
  generateButton.disabled = value;
  stopButton.disabled = !value;
  generateButton.textContent = value ? "Writing…" : "Generate";
}

function fact(name: string, value: string): void {
  const el = document.querySelector<HTMLElement>(`[data-fact="${name}"]`);
  if (el) el.textContent = value;
}

// Each token is its own span, so "Show tokens" can outline them without re-rendering.
function appendToken(text: string, kind: "prompt" | "model"): void {
  const span = document.createElement("span");
  span.className = `tok ${kind} ${tokenCount++ % 2 ? "odd" : "even"}`;
  span.textContent = text;
  output.append(span);
  output.scrollTop = output.scrollHeight;
}

function showCandidates(list: { text: string; probability: number }[]): void {
  candidates.replaceChildren(
    ...list.map(({ text, probability }) => {
      const item = document.createElement("li");
      const label = document.createElement("code");
      label.textContent = JSON.stringify(text).slice(1, -1).replace(/ /g, "·") || "∅";
      const bar = document.createElement("span");
      bar.className = "bar";
      bar.style.setProperty("--p", String(probability));
      const value = document.createElement("small");
      value.textContent = `${(probability * 100).toFixed(probability < 0.1 ? 1 : 0)}%`;
      item.append(label, bar, value);
      return item;
    }),
  );
}

worker.onmessage = (event: MessageEvent<Reply>) => {
  const reply = event.data;
  switch (reply.type) {
    case "ready":
      fact("parameters", reply.parameters.toLocaleString());
      fact("shape", `${reply.layers} × ${reply.heads}`);
      fact("context", `${reply.context} tokens`);
      fact("vocab", `${reply.vocab} tokens`);
      fact("loss", reply.valLoss === undefined ? "n/a" : reply.valLoss.toFixed(2));
      setBusy(false);
      status.textContent = "Ready. Everything runs on this device.";
      break;
    case "prompt":
      output.replaceChildren();
      tokenCount = 0;
      for (const text of reply.tokens) appendToken(text, "prompt");
      break;
    case "token":
      appendToken(reply.text, "model");
      showCandidates(reply.candidates);
      break;
    case "done":
      setBusy(false);
      status.textContent = `${reply.stopped ? "Stopped" : "Done"} · ${reply.tokensPerSecond.toFixed(0)} tokens per second on this device`;
      break;
    case "error":
      setBusy(false);
      generateButton.disabled = true;
      generateButton.textContent = "Unavailable";
      status.textContent = `The model could not load: ${reply.message}`;
      break;
  }
};

temperature.addEventListener("input", () => ($("temperature-value").textContent = Number(temperature.value).toFixed(2)));
length.addEventListener("input", () => ($("length-value").textContent = length.value));
showTokens.addEventListener("change", () => output.classList.toggle("tokens", showTokens.checked));

generateButton.addEventListener("click", () => {
  if (busy) return;
  setBusy(true);
  status.textContent = "Writing…";
  send({
    type: "generate",
    prompt: prompt.value,
    maxTokens: Number(length.value),
    temperature: Number(temperature.value),
    topK: 40,
    seed: Math.floor(Math.random() * 2 ** 31),
  });
});
stopButton.addEventListener("click", () => send({ type: "stop" }));
prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) generateButton.click();
});
