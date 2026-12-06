---
name: "AI Video Clipper"
description: "Implemented local clip-review studio; code-derived visual reference."
colors:
  ink: "#172137"
  muted: "#566278"
  ground: "#edf0f5"
  surface: "#fff"
  line: "#dbe0e8"
  accent: "#f4c84b"
  accent-wash: "#fff7dc"
  focus: "#245ac1"
  success: "#216b4c"
  danger: "#a53035"
  accent-hover: "#edbd32"
  field-border: "#bdc6d5"
  surface-muted: "#f8fafd"
  nav-hover: "#253149"
  nav-active: "#27334b"
  nav-text: "#bbc6db"
  selected-border: "#c39825"
  selected-wash: "#fffae9"
  success-wash: "#dfebe4"
  pending-wash: "#fff1ca"
  pending-text: "#765816"
  signal-gold: "#b78a08"
typography:
  headline:
    fontFamily: "Manrope, sans-serif"
    fontSize: "32px"
    fontWeight: 800
    lineHeight: 1.3
    letterSpacing: "-0.025em"
  headline-mobile:
    fontFamily: "Manrope, sans-serif"
    fontSize: "28px"
    fontWeight: 800
    lineHeight: 1.3
    letterSpacing: "-0.025em"
  section-title:
    fontFamily: "Manrope, sans-serif"
    fontSize: "19px"
    fontWeight: 750
    lineHeight: 1.5
    letterSpacing: "-0.025em"
  clip-title:
    fontFamily: "Manrope, sans-serif"
    fontSize: "17px"
    fontWeight: 750
    lineHeight: 1.5
    letterSpacing: "-0.025em"
  body:
    fontFamily: "Manrope, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.55
  label:
    fontFamily: "Manrope, sans-serif"
    fontSize: "14px"
    fontWeight: 700
    lineHeight: 1.55
  helper:
    fontFamily: "Manrope, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.6
rounded:
  badge: "5px"
  control-small: "6px"
  control: "8px"
  moment: "9px"
  processing: "12px"
  panel: "16px"
spacing:
  space-4: "4px"
  space-8: "8px"
  space-12: "12px"
  space-16: "16px"
  space-20: "20px"
  space-24: "24px"
  space-28: "28px"
  space-32: "32px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "13px 19px"
    height: "48px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "13px 19px"
    height: "48px"
  button-compact:
    padding: "9px 13px"
    height: "40px"
  url-field:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "0 15px"
  nav-item:
    textColor: "{colors.nav-text}"
    rounded: "{rounded.control}"
    padding: "11px 13px"
    height: "46px"
  nav-item-active:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.ink}"
  selection-mode:
    rounded: "{rounded.control-small}"
    padding: "7px 12px"
  status-complete:
    backgroundColor: "{colors.success-wash}"
    textColor: "{colors.success}"
    rounded: "{rounded.badge}"
    padding: "5px 9px"
  status-pending:
    backgroundColor: "{colors.pending-wash}"
    textColor: "{colors.pending-text}"
  origin-manual:
    textColor: "#42516d"
    rounded: "{rounded.badge}"
    padding: "3px 7px"
  origin-ai:
    backgroundColor: "{colors.accent-wash}"
    textColor: "#785b15"
  moment-card:
    textColor: "{colors.ink}"
    rounded: "{rounded.moment}"
    padding: "9px"
  moment-card-selected:
    backgroundColor: "{colors.selected-wash}"
    padding: "8px"
  feedback-panel:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.panel}"
    padding: "21px 23px"
  rating-choice:
    rounded: "{rounded.control-small}"
    padding: "5px"
    width: "43px"
    height: "43px"
---

# Design System: AI Video Clipper

<!-- impeccable:design-map -->
Name: AI Video Clipper
Colors: primary: accent #f4c84b; neutral: ink #172137; primary: accent-wash #fff7dc; primary: accent-hover #edbd32; primary: selected-border #c39825; primary: selected-wash #fffae9 (+16 more in the sidecar)
Fonts: Manrope (headline, headline-mobile, section-title, clip-title, body, label, helper)
Spacing: space-4 4px, space-8 8px, space-12 12px, space-16 16px, space-20 20px, space-24 24px, space-28 28px, space-32 32px
Radius: badge 5px, control-small 6px, control 8px, moment 9px, processing 12px, panel 16px
North Star: "Studio festival (provisional implementation language)"
Rules:
- The State Has a Label Rule. Keep visual selection paired with native checked state or aria-pressed; retain textual origin and processing labels rather than relying on color.
Don't:
- Don't describe the provisional Studio festival direction as a user-approved brand.
- Don't crop preview video to fill its frame; preserve the delivered aspect ratio.
- Don't make rating or selection depend on color or pointer hover alone.
- Don't introduce a display face, shadow scale, or decorative imagery as if it were extracted from this build.
Do:
- Do reuse the implemented color, type, corner, and spacing roles when extending this interface.
- Do keep controls labeled, native radio semantics intact, and visible focus outside clipped regions.
- Do retain manual versus AI origin text and show replay evidence only when data exists.
- Do preserve the mobile order of preview, moments, then feedback.
- Do provide reduced-motion treatment for introduced transitions.
Full: .impeccable/design-full.md (read a section when you need its detail)
