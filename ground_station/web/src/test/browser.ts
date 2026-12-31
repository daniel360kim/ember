/** What jsdom does not have and dialogs, lists and things that are dragged need. Import it for that alone: `import "@/test/browser"`. */

HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
  this.open = true;
};
HTMLDialogElement.prototype.close ??= function (this: HTMLDialogElement) {
  this.open = false;
};
Element.prototype.scrollIntoView ??= () => {};
// Made-up pointers cannot be captured.
Element.prototype.setPointerCapture = () => {};
Element.prototype.hasPointerCapture = () => true;

export {};
