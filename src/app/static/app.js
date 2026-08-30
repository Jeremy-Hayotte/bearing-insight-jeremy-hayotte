"use strict";

const formatFileSize = (bytes) => {
  if (bytes < 1024) return `${bytes} octets`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} Kio`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mio`;
};

const fileInput = document.querySelector("[data-file-input]");
const dropZone = document.querySelector("[data-drop-zone]");
const fileSummary = document.querySelector("[data-file-summary]");

const updateFileSummary = () => {
  const file = fileInput?.files?.[0];
  if (!file || !fileSummary) return;
  fileSummary.textContent = `${file.name} · ${formatFileSize(file.size)}`;
};

if (fileInput && dropZone) {
  fileInput.addEventListener("change", updateFileSummary);
  ["dragenter", "dragover"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("is-dragging");
    });
  });
  dropZone.addEventListener("drop", (event) => {
    const files = event.dataTransfer?.files;
    if (files?.length) {
      fileInput.files = files;
      updateFileSummary();
    }
  });
}

const analysisForm = document.querySelector("[data-analysis-form]");
if (analysisForm) {
  analysisForm.addEventListener("submit", () => {
    const submitButton = analysisForm.querySelector("[data-submit-button]");
    const loadingState = analysisForm.querySelector("[data-loading-state]");
    if (submitButton) {
      submitButton.disabled = true;
      submitButton.value = "Analyse en cours…";
    }
    if (loadingState) loadingState.hidden = false;
  });
}

const printButton = document.querySelector("[data-print-button]");
if (printButton) printButton.addEventListener("click", () => window.print());
