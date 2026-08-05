const deleteModal = document.querySelector("#delete-modal");
const cancelDelete = document.querySelector("#cancel-delete");
const confirmDelete = document.querySelector("#confirm-delete");
const deleteCopy = document.querySelector("#delete-modal-copy");
const imageModal = document.querySelector("#image-modal");
const closeImageModalButton = document.querySelector("#close-image-modal");
const zoomedHistoryImage = document.querySelector("#zoomed-history-image");
const imageModalTitle = document.querySelector("#image-modal-title");
const feedbackCategoryModal = document.querySelector("#feedback-category-modal");
const cancelFeedbackCategory = document.querySelector("#cancel-feedback-category");
const toastStack = document.querySelector("#toast-stack");
let pendingDeleteForm = null;
let pendingFeedbackForm = null;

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

document.querySelectorAll(".filter-panel").forEach((form) => {
  form.querySelectorAll("select, input").forEach((control) => {
    control.addEventListener("change", () => {
      form.submit();
    });
  });
});

function openDeleteModal(form) {
  pendingDeleteForm = form;
  const detectionId = form.dataset.detectionId;

  if (deleteCopy) {
    deleteCopy.textContent = `Classification #${detectionId} and its stored image will be permanently removed.`;
  }

  deleteModal.classList.remove("hidden");
  confirmDelete.focus();
}

function closeDeleteModal() {
  deleteModal.classList.add("hidden");
  pendingDeleteForm = null;
}

function openFeedbackCategoryModal(form) {
  pendingFeedbackForm = form;
  if (feedbackCategoryModal) {
    feedbackCategoryModal.classList.remove("hidden");
    const firstChoice = feedbackCategoryModal.querySelector(".feedback-category-choice");
    if (firstChoice) {
      firstChoice.focus();
    }
  }
}

function closeFeedbackCategoryModal() {
  if (feedbackCategoryModal) {
    feedbackCategoryModal.classList.add("hidden");
  }
  pendingFeedbackForm = null;
}

document.querySelectorAll(".delete-form").forEach((form) => {
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    openDeleteModal(form);
  });
});

document.querySelectorAll(".inline-feedback-form").forEach((form) => {
  const feedbackTypeInput = form.querySelector(".feedback-type-input");
  const correctLabelInput = form.querySelector(".correct-label-input");
  const wrongTrigger = form.querySelector(".feedback-wrong-trigger");

  form.addEventListener("submit", (event) => {
    const submitter = event.submitter;
    if (!feedbackTypeInput || !correctLabelInput || !submitter) {
      return;
    }

    if (submitter.dataset.feedbackType === "correct") {
      feedbackTypeInput.value = "correct";
      correctLabelInput.value = "";
      return;
    }

    if (submitter.dataset.correctLabel) {
      feedbackTypeInput.value = "wrong";
      correctLabelInput.value = submitter.dataset.correctLabel;
      return;
    }

    event.preventDefault();
  });

  if (wrongTrigger) {
    wrongTrigger.addEventListener("click", () => {
      openFeedbackCategoryModal(form);
    });
  }
});

document.querySelectorAll(".feedback-category-choice").forEach((button) => {
  button.addEventListener("click", () => {
    if (!pendingFeedbackForm) {
      closeFeedbackCategoryModal();
      return;
    }

    const feedbackTypeInput = pendingFeedbackForm.querySelector(".feedback-type-input");
    const correctLabelInput = pendingFeedbackForm.querySelector(".correct-label-input");
    if (!feedbackTypeInput || !correctLabelInput) {
      closeFeedbackCategoryModal();
      return;
    }

    feedbackTypeInput.value = "wrong";
    correctLabelInput.value = button.dataset.correctLabel || "";
    pendingFeedbackForm.submit();
  });
});

if (cancelFeedbackCategory) {
  cancelFeedbackCategory.addEventListener("click", closeFeedbackCategoryModal);
}

function openImageModal(button) {
  if (!imageModal || !zoomedHistoryImage) {
    return;
  }

  zoomedHistoryImage.src = button.dataset.imageUrl;
  zoomedHistoryImage.alt = button.dataset.imageTitle || "Expanded classification preview";
  if (imageModalTitle) {
    imageModalTitle.textContent = button.dataset.imageTitle || "Classification image";
  }
  imageModal.classList.remove("hidden");
  if (closeImageModalButton) {
    closeImageModalButton.focus();
  }
}

function closeImageModal() {
  if (imageModal) {
    imageModal.classList.add("hidden");
  }
  if (zoomedHistoryImage) {
    zoomedHistoryImage.removeAttribute("src");
  }
}

document.querySelectorAll(".image-preview-button").forEach((button) => {
  button.addEventListener("click", () => openImageModal(button));
});

if (closeImageModalButton) {
  closeImageModalButton.addEventListener("click", closeImageModal);
}

if (cancelDelete) {
  cancelDelete.addEventListener("click", closeDeleteModal);
}

if (confirmDelete) {
  confirmDelete.addEventListener("click", () => {
    if (pendingDeleteForm) {
      pendingDeleteForm.submit();
    }
  });
}

if (deleteModal) {
  deleteModal.addEventListener("click", (event) => {
    if (event.target === deleteModal) {
      closeDeleteModal();
    }
  });
}

if (imageModal) {
  imageModal.addEventListener("click", (event) => {
    if (event.target === imageModal) {
      closeImageModal();
    }
  });
}

if (feedbackCategoryModal) {
  feedbackCategoryModal.addEventListener("click", (event) => {
    if (event.target === feedbackCategoryModal) {
      closeFeedbackCategoryModal();
    }
  });
}

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && deleteModal && !deleteModal.classList.contains("hidden")) {
    closeDeleteModal();
  }
  if (event.key === "Escape" && imageModal && !imageModal.classList.contains("hidden")) {
    closeImageModal();
  }
  if (event.key === "Escape" && feedbackCategoryModal && !feedbackCategoryModal.classList.contains("hidden")) {
    closeFeedbackCategoryModal();
  }
});
