/* Checking one word: the foot becomes the tool. A right word costs one tap, a wrong vowel three. */
import { el, btn, icoBtn, say, clamp } from "./ui.js";
import { family } from "./model.js";

export class WordTools {
  constructor(foot, desk) {
    Object.assign(this, { foot, desk, typing: false });
    desk.stage.root.addEventListener(
      "click",
      (this.pick = (e) => {
        const b = e.target.closest(".letter");
        if (b) this.letter(+b.dataset.n);
      }),
    );
  }
  end() {
    this.gone = true;
    clearTimeout(this.soon);
  }
  get w() {
    return this.desk.stage.focus;
  }
  get text() {
    return this.desk.stage.draft ?? this.w.t;
  }
  letter(n) {
    const { stage } = this.desk;
    if (this.typing) return;
    stage.swap(() => (stage.letter = stage.letter === n ? -1 : n));
    this.draw();
    stage.root.querySelector(`.slip-side:not([hidden]) .letter[data-n="${n}"]`)?.focus({ preventScroll: true });
  }
  set(t) {
    const { stage } = this.desk;
    stage.swap(() => (stage.draft = t));
  }
  get changed() {
    const { draft } = this.desk.stage;
    return draft !== undefined && draft !== this.w.t;
  }

  draw() {
    const { foot, desk, w } = this,
      { stage, page } = desk;
    if (!w) return;
    if (this.typing) return this.type();
    const st = page.state(w),
      ch = [...this.text],
      n = page.left,
      fam = stage.letter >= 0 ? family(ch[stage.letter] ?? "") : null,
      can = ch.some((c) => family(c));
    const hint = can ? " Touch a letter to change it." : "",
      mute = !w.t && !this.changed,
      words = {
        doubt: "The reader is not sure of this word." + hint,
        "": w.it.sign ? "This stands on a line for a signature." : "The reader is sure of this word." + hint,
        unread: "There is writing here that could not be read.",
        wrong: "You marked this as wrong. Correct it if you like.",
        ok: w.as
          ? { signature: "You said this is a signature.", nothing: "You said this is not writing." }[w.as]
          : w.was
            ? w.was === w.t
              ? "Checked by you."
              : `Checked by you. The reader had: ${w.was}`
            : "Checked by you.",
      }[st];
    const top = el(
        "div",
        "tool-top",
        el("span", "where", n ? `${n} left` : "No doubtful words left"),
        st === "ok"
          ? btn("text", "Undo", () => desk.undo(w))
          : st === "wrong"
            ? btn("text", "Undo", () => desk.mark(w))
            : null,
        btn("text", "Skip", () => desk.next(w)),
        icoBtn("Back to the line", "x", () => desk.leave()),
      ),
      rows = el("div", "tool-rows");
    const forms = (L, cls) => {
      const r = el("div", "family " + cls);
      L.forEach((f) => {
        const b = btn("fam", f, () => {
          ch[stage.letter] = f;
          this.set(ch.join(""));
          this.draw();
          this.foot.querySelector(".fam[aria-pressed=true]")?.focus({ preventScroll: true });
        });
        b.setAttribute("aria-pressed", f === ch[stage.letter]);
        r.append(b);
      });
      return r;
    };
    if (fam?.figure) rows.append(forms(fam.forms.slice(0, 5), "fam-figures"), forms(fam.forms.slice(5), "fam-figures"));
    else if (fam) {
      rows.append(forms(fam.forms, ""));
      if (fam.alike.length) {
        const r = forms(fam.alike, "fam-alike");
        r.prepend(el("span", "", "Looks alike"));
        rows.append(r);
      }
    } else rows.append(el("p", "tool-say", words));
    const keep = btn("main", this.changed ? "Keep the change" : "It is right", () => this.keep(this.text), "ok"),
      is = (t, as) => {
        const b = btn("second", t, () => this.decide(as));
        b.dataset.needs = "";
        return b;
      };
    keep.dataset.needs = "";
    if (mute && st === "unread")
      rows.append(el("div", "two", is("Not writing", "nothing"), is("A signature", "signature")));
    foot.replaceChildren(
      top,
      rows,
      el(
        "div",
        "two",
        ...(mute
          ? [btn("main", "Type it", () => this.open(), "key")]
          : [
              st === "wrong" || this.changed ? null : this.bad(),
              btn("second", "Type", () => this.open(), "key"),
              keep,
            ].filter(Boolean)),
      ),
    );
    foot.dataset.tool = "word";
  }
  /* wrong, in one tap: nothing has to be typed, and the next doubtful word comes */
  bad() {
    const b = btn("second second-doubt", "Wrong", () => {
      const { desk, w } = this;
      if (this.wait || !desk.mark(w)) return;
      desk.next(w);
    });
    b.dataset.needs = "";
    return b;
  }
  /* it is no word: that is kept too, and it is no longer counted */
  decide(as) {
    const { desk, w } = this;
    if (this.wait || !desk.fix(w, "", as)) return;
    say(as === "signature" ? "Kept as a signature." : "Kept as not writing.", "Undo", () => desk.undo(w));
    desk.next(w);
  }
  open() {
    this.typing = true;
    this.desk.root.dataset.typing = "";
    this.type();
  }
  type() {
    const { foot, desk, w } = this;
    if (this.field?.isConnected) return;
    const f = (this.field = el("input", "typed"));
    Object.assign(f, {
      value: this.text,
      autocapitalize: "off",
      autocomplete: "off",
      spellcheck: false,
      enterKeyHint: "done",
      maxLength: 500,
    });
    f.setAttribute("autocorrect", "off");
    f.setAttribute("aria-label", "What is written there");
    const keep = btn("main", "Keep it", () => go(), "ok"),
      say_ = () => {
        keep.querySelector("span").textContent = f.value.trim() || w.unread ? "Keep it" : "Take the word out";
      },
      go = () => {
        const t = f.value.trim().replace(/\s+/g, " ");
        if (!t && w.unread) return say("Type what is written there first.");
        this.keep(t);
      },
      back = () => {
        this.shut();
        this.draw();
      };
    keep.dataset.needs = "";
    f.oninput = () => {
      desk.stage.letter = -1;
      this.set(f.value);
      say_();
    };
    f.onkeydown = (e) => {
      if (e.isComposing) return;
      if (e.key === "Enter") {
        e.preventDefault();
        e.stopPropagation();
        go();
      }
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        back();
      }
    };
    say_();
    foot.replaceChildren(
      el("div", "tool-top", el("span", "where", "Type what is written"), icoBtn("Back to the letters", "x", back)),
      f,
      el("div", "two", keep),
    );
    foot.dataset.tool = "type";
    f.focus({ preventScroll: true });
    f.select();
  }
  shut() {
    this.typing = false;
    this.field = null;
    delete this.desk.root.dataset.typing;
  }
  keep(t) {
    const { desk, w } = this;
    if (this.wait) return;
    t = t.trim();
    if (!t && !this.typing) return;
    this.shut();
    if (!desk.fix(w, t)) return this.draw();
    if (!t) say("The word is taken out.", "Undo", () => desk.undo(w));
    this.wait = true;
    this.soon = setTimeout(
      () => {
        this.wait = false;
        if (!this.gone) desk.next(w);
      },
      t && desk.stage.focus ? 210 : 0,
    ); // the green stroke is seen before the paper goes on
  }
}
