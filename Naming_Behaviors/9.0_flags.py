"""9.0 Flags + review (to build).

HOW TO USE (once built): set SITE and CAMERA in SETTINGS below, then press Run (play button).
No Terminal input.

Collects what needs a person's judgement: low-confidence cases, look-alike behaviors
(confusions), rules that disagree. Reviewing them produces a revised rule version (back to
6.0), not a silent fix.

READS   8.0's behavior confidences, Behaviors/<Name>/rules.json (confusions)
WRITES  a review list per site / camera

Open questions (from the earlier Naming_Behaviors/06_flags/NOTES.md):
    Flagging of observations that model is not confident on.
    Question: What is the hand process of confirming or denying flag and how does that thread into training.
    Thinking go that my responses from the flag script then links back up to the individual behavioral "rule" in its own folder where when apply rule is rerun-prompted by flags to run again it pulls from the new input.
"""

# ===================== SETTINGS: edit, then press Run =====================
SITE = "nycmancolumbuspark"
CAMERA = "cam01"
# ===========================================================================

if __name__ == "__main__":
    raise SystemExit("Not built yet: step 9.0 (Flags + review) is a placeholder. See README.md.")
