const enterButton = document.querySelector("#enter-system");
const transition = document.querySelector("#landing-transition");

if (enterButton && transition) {
  enterButton.addEventListener("click", (event) => {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
      return;
    }

    event.preventDefault();
    const destination = enterButton.href;
    transition.classList.add("is-active");
    transition.setAttribute("aria-hidden", "false");

    window.setTimeout(() => {
      window.location.assign(destination);
    }, 620);
  });
}
