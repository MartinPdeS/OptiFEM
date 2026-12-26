// Keep the shared theme's search, URL filters and result count intact.
document.addEventListener("DOMContentLoaded", () => {
    const grid = document.querySelector(".mpd-explorer:has(.mpd-tools) > .mpd-cards");
    if (!grid) return;
    const groups = new Map();
    for (const card of grid.querySelectorAll(".mpd-card")) {
        const name = card.dataset.section;
        if (!groups.has(name)) {
            const section = document.createElement("section");
            section.className = "example-section";
            const heading = document.createElement("h2");
            heading.textContent = name;
            const cards = document.createElement("div");
            cards.className = "mpd-cards";
            section.append(heading, cards);
            grid.before(section);
            groups.set(name, cards);
        }
        groups.get(name).append(card);
    }
    grid.remove();
});
