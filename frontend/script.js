const textInput = document.getElementById("textInput");
const modelSelect = document.getElementById("modelSelect");
const suggestionsList = document.getElementById("suggestionsList");

function debounce(func, delay) {
    let timer;
    return function(...args) {
        clearTimeout(timer);
        timer = setTimeout(() => func.apply(this, args), delay);
    };
}

let ws = new WebSocket("ws://localhost:8000/ws");

ws.onopen = () => console.log("[INFO] WebSocket connected");
ws.onmessage = (event) => {
    const data = event.data.trim();
    suggestionsList.innerHTML = "";

    if (!data) return;

    const suggestions = data.split(",").map(s => s.trim()).filter(s => s);
    suggestions.forEach(s => {
        const li = document.createElement("li");
        li.textContent = s;
        li.addEventListener("click", () => {
            const words = textInput.value.split(" ");
            if (words.length > 0 && s.startsWith(words[words.length - 1])) {
                words[words.length - 1] = s;
                textInput.value = words.join(" ") + " ";
            } else {
                textInput.value += s + " ";
            }
            suggestionsList.innerHTML = "";
            if (ws.readyState === WebSocket.OPEN) ws.send(textInput.value);
        });
        suggestionsList.appendChild(li);
    });
};

ws.onclose = () => console.log("[INFO] WebSocket closed");
ws.onerror = (err) => console.error("[ERROR] WebSocket error:", err);

textInput.addEventListener("input", debounce(() => {
    if (ws.readyState === WebSocket.OPEN) ws.send(textInput.value);
}, 150));

textInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        e.preventDefault();
        if (ws.readyState === WebSocket.OPEN) ws.send(textInput.value);
    }
    if (e.key === "Tab") {
        e.preventDefault();
        const firstSuggestion = suggestionsList.firstChild;
        if (firstSuggestion) {
            const words = textInput.value.split(" ");
            if (words.length > 0 && firstSuggestion.textContent.startsWith(words[words.length - 1])) {
                words[words.length - 1] = firstSuggestion.textContent;
                textInput.value = words.join(" ") + " ";
            } else {
                textInput.value += firstSuggestion.textContent + " ";
            }
            suggestionsList.innerHTML = "";
            if (ws.readyState === WebSocket.OPEN) ws.send(textInput.value);
        }
    }
});

modelSelect.addEventListener("change", () => {
    const model = modelSelect.value;
    if (ws.readyState === WebSocket.OPEN) ws.send(`MODEL:${model}`);
});

window.addEventListener("load", () => textInput.focus());


