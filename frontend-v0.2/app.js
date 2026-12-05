const models = [
  { id: "CNN-noise", title: "Noise-trained CNN", type: "noise-model" },
  { id: "CNN-clean", title: "Clean-trained CNN", type: "clean-model" },
];

const conditions = [
  { label: "Clean", values: [[79.51, 77.79], [51.74, 48.41]] },
  { label: "20 dB", values: [[75.56, 73.42], [28.40, 22.78]] },
  { label: "10 dB", values: [[72.02, 69.68], [9.80, 3.85]] },
  { label: "0 dB", values: [[59.73, 57.63], [8.34, 1.28]] },
];

const plotColors = ["#0088ff", "#64748b"];

const instances = new WeakMap();

function escapeText(value) {
  return String(value).replace(/[&<>"']/g, char => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

function modelCards(predictions) {
  return models.map(({ id, title, type }) => {
    const { label, decision, reason, elapsed_ms, scores } = predictions[id];
    return `
      <article class="card model ${type}">
        <header><span class="dot"></span>${title}</header>
        <strong class="decision ${decision === "No command" ? "rejected" : ""}">${escapeText(decision)}</strong>
        <p class="meta">Raw top class: ${escapeText(label)}</p>
        <p class="meta">${escapeText(reason)} · ${Number(elapsed_ms).toFixed(1)} ms CPU</p>
        <h3>Top 3 model scores</h3>
        ${scores.map(([name, value]) => `<div class="score">
          <div class="score-label"><span>${escapeText(name)}</span><strong>${(Number(value) * 100).toFixed(1)}%</strong></div>
          <span class="score-track" aria-hidden="true"><span class="score-fill" style="width:${Number(value) * 100}%"></span></span>
        </div>`).join("")}
      </article>`;
  }).join("");
}

function chart(metric, title) {
  const left = 53, bottom = 194, height = 172, area = 665;
  const grid = [0, 20, 40, 60, 80, 100].map(value => {
    const y = bottom - height * value / 100;
    return `<line x1="${left}" y1="${y}" x2="718" y2="${y}" stroke="#e2e2e8"/>
      <text x="43" y="${y+4}" text-anchor="end">${value}%</text>`;
  }).join("");
  const groups = conditions.map(({ label, values }, i) => {
    const center = left + area * (i + .5) / conditions.length;
    return values.map((pair, j) => {
      const value = pair[metric], bar = value * height / 100;
      const x = center - 43 + j * 47;
      return `<rect x="${x}" y="${bottom-bar}" width="39" height="${bar}" fill="${plotColors[j]}" rx="2"/>
        <text x="${x+19.5}" y="${bottom-bar-6}" text-anchor="middle">${value.toFixed(2)}%</text>`;
    }).join("") + `<text x="${center}" y="218" text-anchor="middle">${label}</text>`;
  }).join("");
  return `<section class="card chart">
    <header class="card-head"><h2>${title}</h2><div class="legend">
      <span class="series-blue">Noise-trained CNN</span><span class="series-gray">Clean-trained CNN</span>
    </div></header>
    <svg viewBox="0 0 728 228" role="img" aria-label="${title}. Numerical values are available in Full benchmark data.">
      <g fill="#545c6d" font-size="12">${grid}${groups}</g>
    </svg>
  </section>`;
}

function envelope(samples, left, top, width, height, color) {
  let path = "";
  const bins = Math.min(256, samples.length);
  for (let bin = 0; bin < bins; bin++) {
    const start = Math.floor(bin * samples.length / bins);
    const end = Math.floor((bin + 1) * samples.length / bins);
    let min = Infinity, max = -Infinity;
    for (let i = start; i < end; i++) {
      min = Math.min(min, samples[i]);
      max = Math.max(max, samples[i]);
    }
    const x = left + width * bin / Math.max(1, bins - 1);
    const point = value => (top + height * (1 - Math.max(-1, Math.min(1, value))) / 2).toFixed(2);
    path += `M${x.toFixed(2)},${point(min)}V${point(max)}`;
  }
  return `<path d="${path}" fill="none" stroke="${color}" stroke-width="1.1" vector-effect="non-scaling-stroke"/>`;
}

function waveform(samples, seconds, detailed = false, mixed = null) {
  const width = 720, height = detailed ? 172 : 84;
  const left = detailed ? 36 : 4, right = 8, top = 7, bottom = detailed ? height - 23 : height - 7;
  const plotWidth = width - left - right;
  const center = (top + bottom) / 2;
  const times = detailed ? [0, .25, .5, .75, 1].map(fraction => {
    const x = left + plotWidth * fraction;
    const label = (seconds * fraction).toFixed(fraction === 0 ? 0 : 2);
    return `<path d="M${x} ${top}V${bottom}" stroke="#d7e3f3"/>
      <text x="${x}" y="${height-7}" text-anchor="${fraction===1?"end":"middle"}">${label}${fraction===1?" s":""}</text>`;
  }).join("") : "";
  return `<svg role="img" aria-label="${detailed ? "Audio amplitude over time" : "Clip waveform"}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
    <g fill="#545c6d" font-size="11">${times}<path d="M${left} ${center}H${width-right}" stroke="#d7e3f3"/></g>
    ${envelope(samples,left,top,plotWidth,bottom-top,mixed ? plotColors[1] : plotColors[0])}
    ${mixed ? envelope(mixed,left,top,plotWidth,bottom-top,plotColors[0]) : ""}
  </svg>`;
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const ascii = (offset, value) => Array.from(value).forEach((letter, i) => view.setUint8(offset + i, letter.charCodeAt(0)));
  ascii(0, "RIFF"); view.setUint32(4, buffer.byteLength - 8, true);
  ascii(8, "WAVE"); ascii(12, "fmt "); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  ascii(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((value, i) => {
    const clipped = Math.max(-1, Math.min(1, value));
    view.setInt16(44 + i * 2, Math.round(clipped * (clipped < 0 ? 32768 : 32767)), true);
  });
  return new Blob([buffer], { type: "audio/wav" });
}

function encodeBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error("Could not read the audio for recognition."));
    reader.readAsDataURL(blob);
  });
}

function connect(app) {
  const find = id => app.querySelector("#" + id);
  const handlers = new AbortController();
  const on = (node, event, fn) => node.addEventListener(event, fn, { signal: handlers.signal });

  const tabs = Array.from(app.querySelectorAll('[role="tab"]'));
  const sources = Array.from(app.querySelectorAll("[data-source]"));
  const noiseButtons = Array.from(app.querySelectorAll("[data-noise]"));
  const recordButton = find("record");
  const recordLabel = recordButton.querySelector("span");
  const playButton = find("play");
  const fileInput = find("wav");
  const threshold = find("threshold");
  const player = new Audio();
  let clip;
  let sendTrigger;
  let latestRequest;
  let inFlight;
  let uploadedClipId;
  let playbackUrl;
  let micStream;
  let recorder;
  let stopTimer;
  let acquiring = false;
  let db = null;
  let busy = false;

  function status(message = "") {
    find("audio-status").textContent = message;
    find("audio-status").hidden = !message;
  }

  function recognitionStatus(message = "", error = false) {
    const messageBox = find("result-status");
    messageBox.textContent = message;
    messageBox.dataset.error = String(error);
    messageBox.hidden = !message;
  }

  function showResult(response) {
    if (response.error) {
      find("model-results").hidden = true;
      find("result-note").hidden = true;
      find("comparison").hidden = true;
      recognitionStatus(response.error, true);
      return;
    }
    const { waveform: wave, noise, models: predictions } = response;
    const mixed = wave.mixed;
    find("model-results").innerHTML = modelCards(predictions);
    find("model-results").hidden = false;
    find("result-note").hidden = false;
    find("comparison").hidden = false;
    find("wave-legend").innerHTML = mixed
      ? '<span class="series-gray">Original</span><span class="series-blue">Model input</span>'
      : '<span class="series-blue">Original / Model input</span>';
    find("input-plot").innerHTML = waveform(wave.original, 1, true, mixed);
    const noiseText = noise === null ? "No added noise" : noise + " dB added white noise";
    find("input-meta").textContent = `1.00 s window at ${wave.start.toFixed(2)} s · ${wave.model_sample_rate / 1000} kHz mono · ${noiseText}`;
    find("input-note").textContent = `Source: ${wave.duration.toFixed(2)} s at ${wave.sample_rate.toLocaleString("en")} Hz.`;
    recognitionStatus();
  }

  async function sendNextRequest() {
    if (inFlight || !latestRequest || handlers.signal.aborted) return;
    const request = latestRequest;
    latestRequest = undefined;
    inFlight = request;
    try {
      const payload = {
        id: request.id, clip_id: request.clip.id,
        noise: request.noise, threshold: request.threshold,
      };
      if (request.clip.id !== uploadedClipId) payload.audio = await encodeBase64(request.clip.input);
      if (!handlers.signal.aborted) sendTrigger("analyze", payload);
    } catch (error) {
      inFlight = undefined;
      if (clip?.id === request.clip.id && !latestRequest) recognitionStatus(error.message, true);
      void sendNextRequest();
    }
  }

  function requestRecognition() {
    if (!clip) return;
    latestRequest = { id: crypto.randomUUID(), clip, noise: db, threshold: Number(threshold.value) };
    recognitionStatus("Analyzing audio…");
    void sendNextRequest();
  }

  function setClip(next) {
    player.pause();
    if (playbackUrl) URL.revokeObjectURL(playbackUrl);
    clip = next;
    playbackUrl = URL.createObjectURL(clip.blob);
    player.src = playbackUrl;
    find("preview").innerHTML = waveform(clip.samples, clip.seconds);
    find("clip-meta").textContent = clip.title + " · " + clip.seconds.toFixed(2) + " s";
    find("model-results").hidden = true;
    find("result-note").hidden = true;
    find("comparison").hidden = true;
    requestRecognition();
  }

  async function decodeClip(blob, title, isWav = false) {
    const AudioDecoder = window.AudioContext || window.webkitAudioContext;
    if (!AudioDecoder) throw new Error("Audio decoding is unavailable in this browser.");
    const context = new AudioDecoder();
    try {
      const audio = await context.decodeAudioData(await blob.arrayBuffer());
      if (audio.duration > 30) throw new Error("Choose a clip that is 30 seconds or shorter.");
      const samples = audio.getChannelData(0).slice();
      for (let channel = 1; channel < audio.numberOfChannels; channel++) {
        const channelSamples = audio.getChannelData(channel);
        for (let i = 0; i < samples.length; i++) samples[i] += channelSamples[i];
      }
      if (audio.numberOfChannels > 1) samples.forEach((value, i) => { samples[i] = value / audio.numberOfChannels; });
      const input = isWav ? blob : encodeWav(samples, audio.sampleRate);
      if (!handlers.signal.aborted) setClip({ id: crypto.randomUUID(), samples, seconds: audio.duration, title, blob, input });
    } finally {
      await context.close();
    }
  }

  function updateRecordControls() {
    const recording = recorder?.state === "recording";
    recordButton.dataset.recording = String(recording);
    recordLabel.textContent = recording ? "Stop recording" : "Record";
    recordButton.disabled = acquiring || busy;
    playButton.disabled = !clip || acquiring || recording || busy;
    fileInput.disabled = busy;
    for (const button of sources) button.disabled = acquiring || recording || busy;
  }

  function cleanMic() {
    window.clearTimeout(stopTimer);
    micStream?.getTracks().forEach(track => track.stop());
    micStream = undefined;
  }

  async function record() {
    if (recorder?.state === "recording") {
      recorder.stop();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      status("Microphone recording is unavailable. You can choose a WAV file instead.");
      return;
    }
    acquiring = true;
    player.pause();
    status();
    updateRecordControls();
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (handlers.signal.aborted || find("live").hidden) {
        cleanMic();
        return;
      }
      const chunks = [];
      recorder = new MediaRecorder(micStream);
      const activeRecorder = recorder;
      on(recorder, "dataavailable", event => { if (event.data.size) chunks.push(event.data); });
      on(recorder, "error", () => {
        cleanMic();
        status("Recording stopped unexpectedly. Try again or choose a WAV file.");
        updateRecordControls();
      });
      on(recorder, "stop", async () => {
        cleanMic();
        busy = true;
        updateRecordControls();
        try {
          if (!chunks.length) throw new Error("The microphone returned an empty recording.");
          await decodeClip(new Blob(chunks, { type: activeRecorder.mimeType }), "Your recording");
          if (!handlers.signal.aborted) status();
        } catch (error) {
          status(error.name === "EncodingError" ? "This browser could not decode the recording." : error.message);
        } finally {
          busy = false;
          updateRecordControls();
        }
      });
      recorder.start();
      stopTimer = window.setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, 6000);
      status("Recording. Say a command, then stop.");
    } catch (error) {
      cleanMic();
      status(error.name === "NotAllowedError" ? "Microphone access was denied. You can choose a WAV file instead." : "Could not start recording. Check your microphone or choose a WAV file.");
    } finally {
      acquiring = false;
      updateRecordControls();
    }
  }

  function selectTab(selected) {
    tabs.forEach(tab => {
      const active = tab === selected;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      find(tab.getAttribute("aria-controls")).hidden = !active;
    });
    if (selected.id === "experiment-tab") {
      player.pause();
      if (recorder?.state === "recording") recorder.stop();
    }
  }

  tabs.forEach((tab, index) => {
    on(tab, "click", () => selectTab(tab));
    on(tab, "keydown", event => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (index + 1) % tabs.length;
      selectTab(tabs[next]);
      tabs[next].focus();
    });
  });
  sources.forEach(button => on(button, "click", () => {
    sources.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
    const wav = button.dataset.source === "wav";
    recordButton.hidden = wav;
    find("file-label").hidden = !wav;
    status();
  }));
  noiseButtons.forEach(button => on(button, "click", () => {
    noiseButtons.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
    db = button.dataset.noise === "none" ? null : Number(button.dataset.noise);
    requestRecognition();
  }));
  on(threshold, "input", () => {
    find("threshold-value").textContent = Number(threshold.value).toFixed(2);
  });
  on(threshold, "change", requestRecognition);
  on(recordButton, "click", record);
  on(fileInput, "change", async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (!file) return;
    if (!/\.wav$/i.test(file.name) || file.size === 0 || file.size > 16 * 1024 * 1024) {
      status("Choose a non-empty WAV file no larger than 16 MB.");
      return;
    }
    busy = true;
    updateRecordControls();
    player.pause();
    try {
      await decodeClip(file, "Uploaded WAV", true);
      status();
    } catch (error) {
      status(error.name === "EncodingError" ? "Could not read this WAV file." : error.message);
    } finally {
      busy = false;
      updateRecordControls();
    }
  });
  on(playButton, "click", async () => {
    if (!player.paused) { player.pause(); return; }
    try { await player.play(); }
    catch { status("This clip could not be played."); }
  });
  on(player, "play", () => { playButton.textContent = "Pause clip"; });
  on(player, "pause", () => { playButton.textContent = "Play clip"; });
  on(player, "ended", () => { playButton.textContent = "Play clip"; });

  find("charts").innerHTML = chart(0, "Accuracy by test noise level") + chart(1, "Macro-F1 by test noise level");
  find("benchmark-rows").innerHTML = conditions.map(({ label, values }) => values.map(([accuracy, f1], i) =>
    `<tr><th scope="row">${label}</th><td>${models[i].title}</td><td>${accuracy.toFixed(2)}%</td><td>${f1.toFixed(2)}%</td></tr>`
  ).join("")).join("");
  find("preview").innerHTML = waveform([0], 0);
  updateRecordControls();

  on(window, "pagehide", event => {
    if (event.persisted) {
      player.pause();
      if (recorder?.state === "recording") recorder.stop();
      cleanMic();
      return;
    }
    handlers.abort();
    player.pause();
    if (recorder?.state === "recording") recorder.stop();
    cleanMic();
    if (playbackUrl) URL.revokeObjectURL(playbackUrl);
  });

  return ({ data, setTriggerValue }) => {
    sendTrigger = setTriggerValue;
    const response = data?.response;
    if (!inFlight || !response || response.id !== inFlight.id) return;
    const completed = inFlight;
    inFlight = undefined;
    if (!response.error) uploadedClipId = completed.clip.id;
    if (!latestRequest && clip?.id === completed.clip.id) showResult(response);
    void sendNextRequest();
  };
}

export default function render(args) {
  const app = args.parentElement.querySelector(".speech-app");
  if (!instances.has(app)) instances.set(app, connect(app));
  instances.get(app)(args);
}
