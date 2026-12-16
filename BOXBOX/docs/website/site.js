(() => {
  const navigation = document.querySelector(".section-nav");
  if (!navigation || !("IntersectionObserver" in window)) return;

  const links = Array.from(navigation.querySelectorAll('a[href^="#"]'));
  const sections = links
    .map((link) => document.getElementById(link.hash.slice(1)))
    .filter(Boolean);
  const visible = new Set();

  // The reading indicator is optional; section links also work without it.
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) visible.add(entry.target.id);
        else visible.delete(entry.target.id);
      }
      const current = sections.find((section) => visible.has(section.id));
      if (!current) return;
      for (const link of links) {
        if (link.hash === `#${current.id}`) {
          link.setAttribute("aria-current", "location");
        } else {
          link.removeAttribute("aria-current");
        }
      }
    },
    { rootMargin: "-18% 0px -55% 0px", threshold: 0 },
  );

  sections.forEach((section) => observer.observe(section));
})();

(() => {
  const button = document.querySelector(".copy-button");
  const citation = document.getElementById("bibtex-code");
  const status = document.getElementById("bibtex-copy-status");
  if (!button || !citation || !status) return;

  let resetTimer;
  let copying = false;
  button.hidden = false;
  button.addEventListener("click", async () => {
    if (copying) return;
    copying = true;
    clearTimeout(resetTimer);
    button.setAttribute("aria-disabled", "true");
    button.textContent = "Copying…";
    status.textContent = "";

    try {
      await navigator.clipboard.writeText(citation.textContent.trim());
      button.textContent = "Copied!";
      resetTimer = setTimeout(() => {
        button.textContent = "Copy";
      }, 2000);
    } catch {
      button.textContent = "Copy";
      status.textContent = "Copy failed. Select the citation text to copy it.";
    } finally {
      copying = false;
      button.removeAttribute("aria-disabled");
    }
  });
})();
