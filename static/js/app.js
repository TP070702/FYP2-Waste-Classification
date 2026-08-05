const fileInput = document.querySelector("#image");
const dropTitle = document.querySelector(".drop-title");
const uploadFeedbackModal = document.querySelector("#upload-feedback-modal");
const uploadFeedbackActions = document.querySelector("#upload-feedback-actions");
const uploadFeedbackCorrect = document.querySelector("#upload-feedback-correct");
const uploadFeedbackWrong = document.querySelector("#upload-feedback-wrong");
const uploadCategoryOptions = document.querySelector("#upload-category-options");
const uploadFeedbackCopy = document.querySelector("#upload-feedback-copy");
const uploadFeedbackThanks = document.querySelector("#upload-feedback-thanks");
const uploadDigitalAssistant = document.querySelector("#upload-digital-assistant");
const uploadAssistantStatus = document.querySelector("#upload-assistant-status");
const uploadBinCategory = document.querySelector("#upload-bin-category");
const toastStack = document.querySelector("#toast-stack");
const retrainForm = document.querySelector("#retrain-form");
const retrainWarningModal = document.querySelector("#retrain-warning-modal");
const confirmRetrain = document.querySelector("#confirm-retrain");
const dismissRetrainWarning = document.querySelector("#dismiss-retrain-warning");
const retrainingOverlay = document.querySelector("#retraining-overlay");
const retrainingStage = document.querySelector("#retraining-stage");
const retrainingMessage = document.querySelector("#retraining-message");
const retrainingProgressBar = document.querySelector("#retraining-progress-bar");
const retrainingPercent = document.querySelector("#retraining-percent");
const retrainingCount = document.querySelector("#retraining-count");
const cancelRetraining = document.querySelector("#cancel-retraining");

let uploadFeedbackSaving = false;
let retrainingPollTimer = null;

if (fileInput && dropTitle) {
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    dropTitle.textContent = file ? file.name : "Choose waste image";
  });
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

function formatCategory(category) {
  if (category === "paper_cardboard") {
    return "Paper & Cardboard";
  }

  return String(category || "selected bin")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function setUploadAssistantMood(mood, message) {
  if (uploadDigitalAssistant) {
    uploadDigitalAssistant.classList.remove("assistant-neutral", "assistant-happy", "assistant-sad", "assistant-thinking");
    uploadDigitalAssistant.classList.add(`assistant-${mood}`);
  }

  if (uploadAssistantStatus && message) {
    uploadAssistantStatus.textContent = message;
  }
}

function closeUploadFeedbackModal() {
  if (uploadFeedbackModal) {
    uploadFeedbackModal.classList.add("hidden");
  }
}

function showUploadThanksAndClose() {
  if (uploadFeedbackActions) {
    uploadFeedbackActions.classList.add("hidden");
  }
  if (uploadCategoryOptions) {
    uploadCategoryOptions.classList.add("hidden");
  }
  if (uploadFeedbackThanks) {
    uploadFeedbackThanks.textContent = "Thank you \uD83D\uDE0A";
    uploadFeedbackThanks.classList.remove("hidden");
  }
  if (uploadFeedbackCopy) {
    uploadFeedbackCopy.textContent = "Admin feedback has been recorded.";
  }
  setUploadAssistantMood("happy", "Learning update saved. Thank you.");
  window.setTimeout(closeUploadFeedbackModal, 1800);
}

async function submitUploadFeedback(feedbackType, correctLabel = null) {
  if (!uploadFeedbackModal || uploadFeedbackSaving) {
    return;
  }

  const detectionId = uploadFeedbackModal.dataset.detectionId;
  if (!detectionId) {
    return;
  }

  uploadFeedbackSaving = true;
  const payload = { feedback_type: feedbackType };
  if (correctLabel) {
    payload.correct_label = correctLabel;
  }

  setUploadAssistantMood(feedbackType === "correct" ? "happy" : "thinking", "Saving admin feedback signal...");

  try {
    const response = await fetch(`/detections/${detectionId}/feedback-json`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!data.ok) {
      uploadFeedbackSaving = false;
      setUploadAssistantMood("sad", data.error || "I could not save that feedback.");
      showToast(data.error || "Feedback could not be saved.", "error");
      return;
    }

    showToast(data.toast_message || "Feedback saved.", "success");
    showUploadThanksAndClose();
  } catch (error) {
    uploadFeedbackSaving = false;
    setUploadAssistantMood("sad", "Connection signal dropped. Feedback was not saved.");
    showToast("Connection signal dropped. Feedback was not saved.", "error");
  }
}

if (uploadFeedbackModal) {
  const predictedCategory = formatCategory(uploadFeedbackModal.dataset.className);
  if (uploadBinCategory) {
    uploadBinCategory.textContent = predictedCategory;
  }
  setUploadAssistantMood("thinking", `I think this belongs in ${predictedCategory}.`);

  uploadFeedbackModal.addEventListener("click", (event) => {
    if (event.target === uploadFeedbackModal) {
      closeUploadFeedbackModal();
    }
  });
}

if (uploadFeedbackCorrect) {
  uploadFeedbackCorrect.addEventListener("click", () => {
    submitUploadFeedback("correct");
  });
}

if (uploadFeedbackWrong) {
  uploadFeedbackWrong.addEventListener("click", () => {
    if (uploadFeedbackActions) {
      uploadFeedbackActions.classList.add("hidden");
    }
    if (uploadCategoryOptions) {
      uploadCategoryOptions.classList.remove("hidden");
    }
    if (uploadFeedbackCopy) {
      uploadFeedbackCopy.textContent = "Select the correct category for this uploaded image.";
    }
    setUploadAssistantMood("sad", "Oops. Teach me the correct category.");
  });
}

document.querySelectorAll(".upload-category-option").forEach((button) => {
  button.addEventListener("click", () => {
    setUploadAssistantMood("thinking", `Updating decision to ${formatCategory(button.dataset.category)}...`);
    submitUploadFeedback("wrong", button.dataset.category);
  });
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && uploadFeedbackModal && !uploadFeedbackModal.classList.contains("hidden")) {
    closeUploadFeedbackModal();
  }
});

function openRetrainWarning() {
  if (retrainWarningModal) {
    retrainWarningModal.classList.remove("hidden");
  }
}

function closeRetrainWarning() {
  if (retrainWarningModal) {
    retrainWarningModal.classList.add("hidden");
  }
}

function showRetrainingOverlay() {
  if (retrainingOverlay) {
    retrainingOverlay.classList.remove("hidden");
    document.body.classList.add("retraining-locked");
  }
}

function hideRetrainingOverlay() {
  if (retrainingOverlay) {
    retrainingOverlay.classList.add("hidden");
    document.body.classList.remove("retraining-locked");
  }
}

function updateRetrainingOverlay(data) {
  if (!retrainingOverlay || !data || data.active === false) {
    return;
  }

  const percent = Math.max(0, Math.min(100, Number(data.percent || 0)));
  showRetrainingOverlay();

  if (retrainingStage) {
    retrainingStage.textContent = data.stage || "Retraining model";
  }
  if (retrainingMessage) {
    retrainingMessage.textContent = data.message || "The model is learning from verified feedback images.";
  }
  if (retrainingProgressBar) {
    retrainingProgressBar.style.width = `${percent}%`;
  }
  if (retrainingPercent) {
    retrainingPercent.textContent = `${Math.round(percent)}%`;
  }
  if (retrainingCount) {
    const count = Number(data.feedback_image_count || 0);
    retrainingCount.textContent = `${count} feedback image${count === 1 ? "" : "s"}`;
  }
  if (cancelRetraining) {
    cancelRetraining.disabled = !data.can_cancel;
  }
}

async function pollRetrainingProgress() {
  if (!retrainingOverlay) {
    return;
  }

  const progressUrl = retrainingOverlay.dataset.progressUrl;
  if (!progressUrl) {
    return;
  }

  try {
    const response = await fetch(progressUrl, { headers: { "X-Requested-With": "fetch" } });
    const data = await response.json();
    updateRetrainingOverlay(data);

    if (data.active && data.running) {
      retrainingPollTimer = window.setTimeout(pollRetrainingProgress, 1800);
      return;
    }

    if (data.active && data.status) {
      const type = data.status === "completed" ? "success" : data.status === "cancelled" ? "info" : "error";
      showToast(data.message || "Retraining finished.", type);
      window.setTimeout(() => {
        window.location.href = retrainingOverlay.dataset.settingsUrl || window.location.href;
      }, 1400);
      return;
    }

    hideRetrainingOverlay();
  } catch (error) {
    retrainingPollTimer = window.setTimeout(pollRetrainingProgress, 3000);
  }
}

if (retrainForm) {
  retrainForm.addEventListener("submit", (event) => {
    event.preventDefault();
    openRetrainWarning();
  });
}

if (dismissRetrainWarning) {
  dismissRetrainWarning.addEventListener("click", closeRetrainWarning);
}

if (retrainWarningModal) {
  retrainWarningModal.addEventListener("click", (event) => {
    if (event.target === retrainWarningModal) {
      closeRetrainWarning();
    }
  });
}

if (confirmRetrain && retrainForm) {
  confirmRetrain.addEventListener("click", async () => {
    closeRetrainWarning();
    showRetrainingOverlay();
    updateRetrainingOverlay({
      active: true,
      running: true,
      stage: "Starting retraining",
      message: "Preparing verified feedback images for YOLO.",
      percent: 1,
      can_cancel: false,
    });

    try {
      const response = await fetch(retrainForm.action, {
        method: "POST",
        headers: { "X-Requested-With": "fetch" },
      });
      const data = await response.json();
      if (!data.ok) {
        hideRetrainingOverlay();
        showToast(data.error || "Retraining could not start.", "error");
        return;
      }
      updateRetrainingOverlay(data.job);
      pollRetrainingProgress();
    } catch (error) {
      hideRetrainingOverlay();
      showToast("Retraining could not start.", "error");
    }
  });
}

if (cancelRetraining && retrainingOverlay) {
  cancelRetraining.addEventListener("click", async () => {
    const cancelUrl = retrainingOverlay.dataset.cancelUrl;
    if (!cancelUrl) {
      return;
    }
    cancelRetraining.disabled = true;
    updateRetrainingOverlay({
      active: true,
      running: true,
      stage: "Cancelling retraining",
      message: "Stopping the training process. Feedback images will remain unused.",
      percent: 100,
      can_cancel: false,
    });
    try {
      const response = await fetch(cancelUrl, {
        method: "POST",
        headers: { "X-Requested-With": "fetch" },
      });
      const data = await response.json();
      showToast(data.message || data.error || "Cancellation requested.", data.ok ? "info" : "error");
      pollRetrainingProgress();
    } catch (error) {
      showToast("Could not cancel retraining.", "error");
      cancelRetraining.disabled = false;
    }
  });
}

if (retrainingOverlay && !retrainingOverlay.classList.contains("hidden")) {
  showRetrainingOverlay();
  pollRetrainingProgress();
}
