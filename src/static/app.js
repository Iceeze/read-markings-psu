const photo = document.querySelector("#photo");
const drop = document.querySelector("#drop");
const preview = document.querySelector("#preview");
const filename = document.querySelector("#filename");
const empty = document.querySelector("#empty");
const recognize = document.querySelector("#recognize");
const number = document.querySelector("#number");
const copy = document.querySelector("#copy");
const error = document.querySelector("#error");
const examples = document.querySelectorAll("[data-file]");
let selected = null;

function clearResult() {
  number.value = "";
  copy.disabled = true;
  copy.querySelector("span").textContent = "Копировать";
  error.textContent = "";
}

function selectFile(file) {
  selected = null;
  clearResult();
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.hidden = filename.hidden = true;
  empty.hidden = false;
  if (!file || !/\.(jpe?g|png)$/i.test(file.name)) {
    error.textContent = "Выберите один файл JPG или PNG.";
    return;
  }
  selected = file;
  preview.src = URL.createObjectURL(file);
  filename.textContent = file.name + " · Заменить";
  empty.hidden = true;
  preview.hidden = filename.hidden = false;
}

preview.onerror = () => {
  selectFile(null);
  error.textContent = "Не удалось открыть фото. Выберите другой файл.";
};

photo.onchange = () => {
  if (photo.files.length) selectFile(photo.files[0]);
  photo.value = "";
};
drop.ondragover = event => {
  event.preventDefault();
  drop.classList.add("over");
};
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("over");
  const files = event.dataTransfer.files;
  if (!photo.disabled) selectFile(files.length === 1 ? files[0] : null);
};

function busy(value) {
  photo.disabled = recognize.disabled = value;
  for (const button of examples) button.disabled = value;
}

for (const button of examples) {
  button.onclick = async () => {
    busy(true);
    try {
      const response = await fetch(button.querySelector("img").src);
      if (!response.ok) throw new Error();
      selectFile(new File([await response.blob()], button.dataset.file, { type: "image/jpeg" }));
    } catch {
      error.textContent = "Не удалось загрузить пример.";
    } finally {
      busy(false);
    }
  };
}

recognize.onclick = async () => {
  if (!selected) {
    error.textContent = "Сначала выберите фотографию.";
    return;
  }
  busy(true);
  clearResult();
  const label = recognize.querySelector("span");
  label.textContent = "Распознаём…";
  const data = new FormData();
  data.append("photo", selected);
  try {
    const response = await fetch("/recognize", { method: "POST", body: data });
    const result = await response.json();
    if (response.ok) {
      number.value = result.number;
      copy.disabled = false;
    } else {
      error.textContent = result.error;
    }
  } catch {
    error.textContent = "Не удалось распознать фото. Проверьте запуск сервера и повторите попытку.";
  } finally {
    busy(false);
    label.textContent = "Распознать";
  }
};

copy.onclick = async () => {
  try {
    await navigator.clipboard.writeText(number.value);
    copy.querySelector("span").textContent = "Скопировано";
  } catch {
    number.select();
    error.textContent = "Нажмите Ctrl+C, чтобы скопировать выделенный номер.";
  }
};
