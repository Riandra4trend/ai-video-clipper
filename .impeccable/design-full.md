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

## Overview

**Creative North Star: "Studio festival (provisional implementation language)"**

This is a record of the implemented local review interface, grounded in src/clipper/web/static/styles.css, index.html, and app.js, with desktop, tablet, and mobile review screenshots. Ink navy navigation, pale ground, white work panes, and saffron actions give real media the strongest visual presence. Compact Manrope typography keeps metadata and editable feedback close to the clip.

“Studio festival” describes the reversible implementation assumption announced during the build. It is not a user-approved identity, an approved composition, or a commitment for unrelated future surfaces. The code-led Operate surface is the reference; no generated artwork establishes a broader brand.

**Key Characteristics:**
- Real video carries the imagery; preview media uses contain rather than cropping.
- White work panes sit on a pale ground, beside navy navigation.
- Saffron identifies primary actions and current navigation; selected moments use a gold border and pale wash.
- Native inputs, radio groups, visible focus, and responsive review order remain part of the interface.

## Colors

The implementation pairs a dark structural shell with light work surfaces and a warm action accent. Frontmatter records reused values; the CSS remains the implementation source.

### Primary

- **Saffron accent:** primary create/download actions, active navigation, selected text, and filled rating stars. Its deeper hover variant provides pointer feedback.
- **Saffron wash:** AI origin badges; the selected moment uses its own pale wash and gold border, and the viewer repeats the same complete gold frame.

### Neutral

- **Ink navy:** primary text and navigation shell. Navigation hover and active-history backgrounds are separate dark tones.
- **Pale ground:** page background and quiet control backgrounds.
- **White surface:** source form, viewer metadata, moments, and feedback panes.
- **Muted slate:** helper text and metadata; light line and field-border values define pane and input edges.
- **Subtle surface:** notices and empty states.

The focus blue is an interaction color. Green text and wash identify completed run status; pending status has amber text and wash. Danger red identifies inline errors. Signal gold draws the progress fill and actual replay bars. These semantic colors are separate from the action accent.

**The State Has a Label Rule.** Keep visual selection paired with native checked state or aria-pressed; retain textual origin and processing labels rather than relying on color.

## Typography

**Display Font:** No separate display face is implemented.
**Body Font:** Manrope, sans-serif; self-hosted variable Latin WOFF2, weights 200–800, swap loading, font synthesis disabled.

The same compact sans carries headings, actions, and metadata. Headings use balanced wrapping and a small negative tracking; timestamps and counts use tabular numerals where specified.

### Hierarchy

- **Headline:** workspace heading uses the headline token; it becomes 29px below 960px and uses headline-mobile below 700px.
- **Section title:** result headings and feedback heading use the section-title scale. Result headings reduce to 17px on mobile and wrap long source titles; their maximum is 68ch.
- **Clip title:** viewer heading uses clip-title, reduced to 16px below 700px. Moment titles use 14px, weight 750, line-height 1.5, and a two-line clamp.
- **Body:** body is the inherited base; interface descriptions typically use 13–15px. This is a dense operating surface, not a long-form reading scale.
- **Label:** field labels use label. Buttons use 14px, weight 750, line-height 1.5; navigation uses 14px, weight 650.
- **Helper:** form helper text uses helper. Badges and metadata range from 11–13px; preserve their stronger contrast and adjacent labels.
- **Wordmark:** the implemented clipper wordmark uses 29px/1, weight 800, tracking −0.04em; it scales down in the top navigation.

## Layout

The desktop shell is a 208px navigation rail plus a flexible work area. The rail is sticky, 100dvh high, with scrolling run history. The workspace caps at 1700px and uses 34px 40px 22px padding. Source controls precede the results. The review grid is a flexible viewer beside a 292px moments pane, with feedback below the viewer and gaps of 22px vertically and 28px horizontally.

At a minimum width of 1650px, workspace side padding increases to 52px, the moments pane to 312px, and the video frame to 450px high. At a maximum of 1200px, the rail becomes 180px, workspace padding 28px, moments width 250px, grid gap 20px, and frame height 330px. At a maximum of 960px, the rail becomes a static horizontal top bar, history and sidebar notes hide, and a native video select appears. The review columns remain until 700px.

At a maximum of 700px, workspace padding is 23px 17px 20px; source input and create action stack; review order becomes viewer, moments, feedback. Moment cards become rows with a 94px thumbnail, the list caps at 278px high, and the video frame is 360px high. At a maximum of 380px, the wordmark shrinks again and navigation icons hide while their text remains. The document minimum width is 320px.

Reuse the observed small spacing vocabulary in frontmatter without forcing all existing measured padding onto a new scale. Long titles and error messages wrap; flexible grid children use a zero minimum width. Desktop moment scrolling caps at 560px. The default video frame height is clamp(310px, 41vh, 410px), with contained video and a dark background.

## Elevation & Depth

Most depth comes from a navy shell, pale ground, white panes, and thin borders. There is no resting card shadow or general elevation scale. The checked selection-mode segment is the exception: a small 0 1px 3px #17213716 shadow separates its white face from the control track.

Buttons and moment rows lift by 1px on hover; buttons press down by 1px on activation. Moment imagery scales to 1.025 on hover. The viewer has a 280ms settle animation when the source changes. State transitions use the durations captured in the sidecar and the shared ease curve. Reduced-motion media rules remove animations, transitions, and smooth CSS scrolling.

## Shapes

Large work panes share the panel radius. Buttons and primary text controls share the control radius; compact segmented items and native selects use control-small, small badges use badge, moment cards use moment, and processing panes use processing. Viewer top corners are 15px inside the 16px exterior. Borders are generally 1px; the viewer uses a complete 2px gold border, matching the selected moment. A selected moment becomes 2px with padding reduced by 1px to keep its footprint stable. Empty states use a dashed border.

Icons are line SVGs with round caps and joins, typically 20px with a 1.7 stroke; controls commonly use 14–18px variants. They accompany text or accessible names. The YouTube indicator is the existing red service icon, not an additional house accent.

## Components

### Buttons

Primary actions are saffron with navy text; secondary actions are white with a gray border. Both use the control corner and standard padding in frontmatter. The compact variant reduces minimum height to 40px and padding to 9px 13px; it is used for download, save feedback, and resume. All share the hover lift and active press. Focus is a 3px blue outline offset by 3px; the navy sidebar uses saffron focus. Disabled buttons and selects use wait cursors and 0.55 opacity. The create action sets aria-busy and changes its text while waiting.

### Inputs / Fields

The URL field combines a service SVG and a borderless text input inside a white bordered wrapper. Its focus-within outline is 2px blue offset by 2px. Search uses the same visible wrapper-focus pattern. Textareas use the control corner, 1px field border, 11px 12px padding, minimum 76px height, and vertical resizing. URL and textarea text become 16px on mobile. Keep explicit labels and helper descriptions; inline errors use role=alert. Native selects retain accessible labels and a separate pointer-transparent chevron.

### Navigation

The primary navigation consists of two filter buttons, not page links. Active selection uses saffron and aria-pressed; hover uses the dark navigation-hover fill and white text. Run-history buttons use a more subtle dark active fill with a visible border and their own aria-pressed state. Focus is retained across list refreshes where possible. Below 960px, the primary filter remains visible while run selection moves to a native select.

### Selection modes and aspect controls

Selection modes are native radio inputs with a visually hidden legend and custom segment faces. Checked segments have a white surface and the single small shadow; keyboard focus outlines the visible segment. Aspect controls are buttons in a labeled group, use aria-pressed, and take a navy fill with white text when active. Do not substitute tab semantics without implementing the tab keyboard model.

### Status and origin badges

Completed run status is green; every other run state uses the pending visual variant with its explicit state text. Manual origin has an outlined neutral badge; AI origin has the saffron-wash variant. The origin text is independent of rating, processing, and replay evidence. Badges are information rather than click targets.

### Moment cards

Each card is a button with aria-pressed. Selected state uses the gold 2px outline and pale wash; hover slightly lifts the card. Title, start time, duration, explicit Manual or AI pick text, and an optional saved rating accompany the real poster. Thumbnail alt text is empty because the adjacent title labels the button. Desktop cards stack imagery above text; mobile cards put a small image beside text. Counts reflect filtering; empty-search copy replaces the absence of rows.

### Preview and evidence

The viewer carries the same complete gold frame as the selected moment. Use native video controls, playsinline, metadata preload, an accessible title including the selected aspect, and object-fit contain. Aspect switching updates the download destination. The origin badge and timing metadata sit below the toolbar. Reasons remain in native details/summary. Manual examples explain their manual provenance; replay charts render only when bins exist. QA warnings are separate text below metadata.

### Feedback

A white panel keeps one-to-five native radio choices, optional comment, save action, and persistence status together. Stars are 43px square targets (40px wide on mobile), with 31px SVGs. Selected stars fill cumulatively through the JavaScript is-on state; hover previews the cumulative rating and pointer leave restores it. The focused radio outlines its visible label. Drafts are preserved per clip in memory and saving is explicit; server errors appear as alerts. Keep the native required radio and textual rating descriptor.

The sidecar's rating sample shows native checked and focused states without a JavaScript dependency; cumulative fill and hover preview across earlier siblings remain app.js behavior rather than a CSS-only promise.

## Do's and Don'ts

### Do:
- **Do** reuse the implemented color, type, corner, and spacing roles when extending this interface.
- **Do** keep controls labeled, native radio semantics intact, and visible focus outside clipped regions.
- **Do** retain manual versus AI origin text and show replay evidence only when data exists.
- **Do** preserve the mobile order of preview, moments, then feedback.
- **Do** provide reduced-motion treatment for introduced transitions.

### Don't:
- **Don't** describe the provisional Studio festival direction as a user-approved brand.
- **Don't** crop preview video to fill its frame; preserve the delivered aspect ratio.
- **Don't** make rating or selection depend on color or pointer hover alone.
- **Don't** introduce a display face, shadow scale, or decorative imagery as if it were extracted from this build.

Feedback status text currently uses green even for unsaved messages, and app.js requests smooth scrolling directly for the empty-state action; neither behavior is canonized as a semantic or reduced-motion rule. This documentation does not repair application behavior or claim a full accessibility audit.
