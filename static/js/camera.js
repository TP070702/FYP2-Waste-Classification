const video = document.querySelector("#browser-camera");
const opencvFeed = document.querySelector("#opencv-feed");
const canvas = document.querySelector("#camera-canvas");
const captureButton = document.querySelector("#browser-capture-button");
const cameraState = document.querySelector("#camera-state");
const motionScore = document.querySelector("#motion-score");
const motionThreshold = document.querySelector("#motion-threshold");
const autoStatus = document.querySelector("#auto-status");
const cameraResult = document.querySelector("#camera-result");
const classificationModal = document.querySelector("#classification-modal");
const binCategory = document.querySelector("#bin-category");
const classificationCopy = document.querySelector("#classification-modal-copy");
const classificationActions = document.querySelector("#classification-actions");
const classificationCorrect = document.querySelector("#classification-correct");
const classificationWrong = document.querySelector("#classification-wrong");
const categoryOptions = document.querySelector("#category-options");
const classificationThanks = document.querySelector("#classification-thanks");
const digitalAssistant = document.querySelector("#digital-assistant");
const assistantStatus = document.querySelector("#assistant-status");
const cameraConfidenceTitle = document.querySelector("#camera-confidence-title");
const cameraConfidenceDetail = document.querySelector("#camera-confidence-detail");
const cameraConfidenceList = document.querySelector("#camera-confidence-list");
const toastStack = document.querySelector("#toast-stack");

const threshold = 18;
let previousSample = null;
let lastAutoCaptureAt = 0;
let isCapturing = false;
let activeDetection = null;
let classificationTimer = null;

function setStatus(message) {
  if (autoStatus) {
    autoStatus.textContent = message;
  }
}

function setResult(message) {
  if (cameraResult) {
    cameraResult.textContent = message;
  }
}

function showToast(message, type = "info") {
  if (!toastStack || !message) {
    return;
  }

  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  toastStack.appendChild(toast);
  window.setTimeout(() => {
    toast.classList.add("toast-out");
    window.setTimeout(() => toast.remove(), 260);
  }, 3200);
}

document.querySelectorAll(".notice p").forEach((message) => {
  showToast(message.textContent, "info");
});

async function startBrowserCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    useOpenCvFallback("Browser camera API is not available. Trying OpenCV fallback.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "environment",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    video.srcObject = stream;
    cameraState.textContent = "Browser ready";
    setResult("Browser camera is ready.");
    setStatus("Auto capture is monitoring the detection area.");
  } catch (error) {
    useOpenCvFallback("Browser camera was blocked or unavailable. Trying OpenCV fallback.");
  }
}

function useOpenCvFallback(message) {
  if (video) {
    video.classList.add("hidden");
  }
  if (opencvFeed) {
    opencvFeed.src = opencvFeed.dataset.feedUrl;
    opencvFeed.classList.remove("hidden");
  }
  if (cameraState) {
    cameraState.textContent = "OpenCV fallback";
  }
  setResult(message);
  setStatus("Use the fallback feed if your webcam appears here.");
}

function drawVideoFrame(targetCanvas) {
  if (!video || !video.videoWidth || !video.videoHeight) {
    return false;
  }

  targetCanvas.width = video.videoWidth;
  targetCanvas.height = video.videoHeight;
  const context = targetCanvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(video, 0, 0, targetCanvas.width, targetCanvas.height);
  return true;
}

function roiBounds(width, height) {
  const roiWidth = Math.floor(width * 0.56);
  const roiHeight = Math.floor(height * 0.52);
  return {
    x: Math.floor((width - roiWidth) / 2),
    y: Math.floor((height - roiHeight) / 2),
    width: roiWidth,
    height: roiHeight,
  };
}

function calculateMotion() {
  if (!drawVideoFrame(canvas)) {
    return 0;
  }

  const context = canvas.getContext("2d", { willReadFrequently: true });
  const roi = roiBounds(canvas.width, canvas.height);
  const step = 16;
  const sample = [];
  const image = context.getImageData(roi.x, roi.y, roi.width, roi.height).data;

  for (let y = 0; y < roi.height; y += step) {
    for (let x = 0; x < roi.width; x += step) {
      const index = (y * roi.width + x) * 4;
      const gray = (image[index] + image[index + 1] + image[index + 2]) / 3;
      sample.push(gray);
    }
  }

  if (!previousSample || previousSample.length !== sample.length) {
    previousSample = sample;
    return 0;
  }

  let total = 0;
  for (let index = 0; index < sample.length; index += 1) {
    total += Math.abs(sample[index] - previousSample[index]);
  }
  previousSample = sample;
  return total / sample.length;
}

function canvasToBlob(targetCanvas) {
  return new Promise((resolve) => {
    targetCanvas.toBlob(resolve, "image/jpeg", 0.9);
  });
}

function formatCategory(category) {
  if (category === "paper_cardboard") {
    return "Paper & Cardboard";
  }

  return String(category || "selected bin")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function iconForCategory(category) {
  return {
    general: "GW",
    glass: "GL",
    metal: "MT",
    paper_cardboard: "PC",
    plastic: "PL",
  }[category] || "??";
}

function renderConfidenceList(rows) {
  if (!cameraConfidenceList) {
    return;
  }

  cameraConfidenceList.innerHTML = "";
  (rows || []).forEach((row) => {
    const item = document.createElement("div");
    item.className = "confidence-row";

    const icon = document.createElement("span");
    icon.className = `class-icon small class-${row.class_name}`;
    icon.textContent = row.class_icon || iconForCategory(row.class_name);

    const name = document.createElement("span");
    name.className = "confidence-name";
    name.textContent = row.display_class || formatCategory(row.class_name);

    const bar = document.createElement("span");
    bar.className = "confidence-bar";
    bar.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(0, Math.min(100, Number(row.probability || 0) * 100)).toFixed(2)}%`;
    bar.appendChild(fill);

    const value = document.createElement("strong");
    value.textContent = `${(Number(row.probability || 0) * 100).toFixed(2)}%`;

    item.append(icon, name, bar, value);
    cameraConfidenceList.appendChild(item);
  });
}

function setAssistantMood(mood, message) {
  if (digitalAssistant) {
    digitalAssistant.classList.remove("assistant-neutral", "assistant-happy", "assistant-sad", "assistant-thinking");
    digitalAssistant.classList.add(`assistant-${mood}`);
  }

  if (assistantStatus && message) {
    assistantStatus.textContent = message;
  }
}

function resetClassificationModal() {
  if (classificationActions) {
    classificationActions.classList.remove("hidden");
  }
  if (categoryOptions) {
    categoryOptions.classList.add("hidden");
  }
  if (classificationThanks) {
    classificationThanks.classList.add("hidden");
  }
  if (classificationCopy) {
    classificationCopy.textContent = "Confirm whether this sorting decision is correct.";
  }
  setAssistantMood("neutral", "Scan result ready. Awaiting your signal.");
}

function closeClassificationModal() {
  if (classificationTimer) {
    window.clearTimeout(classificationTimer);
    classificationTimer = null;
  }
  if (classificationModal) {
    classificationModal.classList.add("hidden");
  }
  activeDetection = null;
}

function openClassificationModal(result) {
  if (!classificationModal || !result) {
    return;
  }

  activeDetection = result;
  resetClassificationModal();

  if (binCategory) {
    binCategory.textContent = formatCategory(result.class_name);
  }
  if (cameraConfidenceTitle && result.confidence_explanation) {
    cameraConfidenceTitle.textContent = result.confidence_explanation.title;
  }
  if (cameraConfidenceDetail && result.confidence_explanation) {
    cameraConfidenceDetail.textContent = result.confidence_explanation.detail;
  }
  renderConfidenceList(result.class_probabilities);
  setAssistantMood("thinking", `I think this belongs in ${formatCategory(result.class_name)}.`);

  classificationModal.classList.remove("hidden");
  classificationCorrect.focus();

  classificationTimer = window.setTimeout(() => {
    closeClassificationModal();
  }, 5000);
}

function showThanksAndClose() {
  if (classificationTimer) {
    window.clearTimeout(classificationTimer);
    classificationTimer = null;
  }
  if (classificationActions) {
    classificationActions.classList.add("hidden");
  }
  if (categoryOptions) {
    categoryOptions.classList.add("hidden");
  }
  if (classificationThanks) {
    classificationThanks.textContent = "Thank you \uD83D\uDE0A";
    classificationThanks.classList.remove("hidden");
  }
  if (classificationCopy) {
    classificationCopy.textContent = "Your feedback has been recorded.";
  }
  setAssistantMood("happy", "Learning update saved. Thank you.");
  window.setTimeout(closeClassificationModal, 1800);
}

async function submitClassificationFeedback(feedbackType, correctLabel = null) {
  if (!activeDetection || !activeDetection.id) {
    return;
  }

  const payload = { feedback_type: feedbackType };
  if (correctLabel) {
    payload.correct_label = correctLabel;
  }
  setAssistantMood(feedbackType === "correct" ? "happy" : "thinking", "Saving your feedback signal...");

  try {
    const response = await fetch(`/detections/${activeDetection.id}/feedback-json`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!data.ok) {
      setAssistantMood("sad", "I could not save that feedback.");
      setResult(data.error || "Could not save feedback.");
      showToast(data.error || "Feedback could not be saved.", "error");
      return;
    }

    showToast(data.toast_message || "Feedback saved.", "success");
    if (data.retraining_status && data.retraining_status.ready) {
      showToast("Retraining is ready.", "success");
    }
    showThanksAndClose();
  } catch (error) {
    setAssistantMood("sad", "Connection signal dropped. Feedback was not saved.");
    setResult("Could not save feedback.");
    showToast("Connection signal dropped. Feedback was not saved.", "error");
  }
}

async function captureBrowserFrame(reason = "manual") {
  if (isCapturing || !drawVideoFrame(canvas)) {
    return;
  }

  isCapturing = true;
  captureButton.disabled = true;
  setResult(reason === "auto" ? "Motion detected. Classifying..." : "Classifying camera frame...");

  const blob = await canvasToBlob(canvas);
  const formData = new FormData();
  formData.append("image", blob, `${reason}_camera.jpg`);

  try {
    const response = await fetch("/camera/browser-capture", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!data.ok) {
      setResult(data.error || "Camera capture failed.");
      return;
    }

    const confidence = (Number(data.result.confidence) * 100).toFixed(2);
    const reviewText = data.result.needs_review ? " Needs review." : "";
    setResult(`Captured ${formatCategory(data.result.class_name)} at ${confidence}% confidence.${reviewText}`);
    openClassificationModal(data.result);
  } catch (error) {
    setResult("Could not send camera frame to Flask.");
  } finally {
    isCapturing = false;
    captureButton.disabled = false;
  }
}

function monitorBrowserMotion() {
  if (!video || video.classList.contains("hidden")) {
    return;
  }

  const score = calculateMotion();
  if (motionScore) {
    motionScore.textContent = score.toFixed(2);
  }
  if (motionThreshold) {
    motionThreshold.textContent = threshold.toFixed(2);
  }

  const now = Date.now();
  if (score >= threshold && now - lastAutoCaptureAt > 6000) {
    lastAutoCaptureAt = now;
    captureBrowserFrame("auto");
  }
}

if (captureButton) {
  captureButton.addEventListener("click", () => captureBrowserFrame("manual"));
}

if (classificationCorrect) {
  classificationCorrect.addEventListener("click", () => {
    submitClassificationFeedback("correct");
  });
}

if (classificationWrong) {
  classificationWrong.addEventListener("click", () => {
    if (classificationTimer) {
      window.clearTimeout(classificationTimer);
      classificationTimer = null;
    }
    if (classificationActions) {
      classificationActions.classList.add("hidden");
    }
    if (categoryOptions) {
      categoryOptions.classList.remove("hidden");
    }
    if (classificationCopy) {
      classificationCopy.textContent = "Select the correct smart bin category.";
    }
    setAssistantMood("sad", "Oops. Teach me the correct category.");
    classificationTimer = window.setTimeout(() => {
      closeClassificationModal();
    }, 5000);
  });
}

document.querySelectorAll(".category-option").forEach((button) => {
  button.addEventListener("click", () => {
    setAssistantMood("thinking", `Updating decision to ${formatCategory(button.dataset.category)}...`);
    submitClassificationFeedback("wrong", button.dataset.category);
  });
});

if (classificationModal) {
  classificationModal.addEventListener("click", (event) => {
    if (event.target === classificationModal) {
      closeClassificationModal();
    }
  });
}

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && classificationModal && !classificationModal.classList.contains("hidden")) {
    closeClassificationModal();
  }
});

startBrowserCamera();
window.setInterval(monitorBrowserMotion, 1200);
