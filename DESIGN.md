---
name: stock-ml-evaluation-report
description: Technical research report for a quarterly cross-sectional stock ML backtest
colors: Data Viz System neutral surfaces with blue, orange, yellow, and olive model accents
typography: System Sans Variable with restrained technical hierarchy
spacing: 12px and 24px rhythm using space-12 and space-24
rounded: corner-radius/cr-24 for report cards and controls
surfaces: 1140px desktop canvas, 800px reading measure, 48px top bar, 24px page gutter
components: top-bar, metric-card, report-block, chart-block, table-list, popover-menu
implementation: Canonical portable Data Analytics artifact reader and semantic fallback
---

## Overview

This is a technical, answer-first research report. It uses the shared report reader so the enhanced and semantic fallback views carry the same evidence. Users can customize narrative and block order through the canonical artifact source rather than hand-editing the generated HTML.

## Colors

- `bg/primary`, `bg/secondary`, and `bg/tertiary` define the surface hierarchy.
- `border/light` and `border/default` keep tables and chart cards quiet.
- `text/primary`, `text/secondary`, and `text/tertiary` preserve readable contrast.
- `icon/accent` is reserved for small source affordances.
- Model comparisons use `blue/500`, `green/700`, `purple/500`, plus approved orange and yellow roots.
- Signed values use a zero reference and diverging tone; meaning never relies on color alone.

## Typography

- Primary family: `System Sans Variable`.
- Metadata: `text/xs/normal` and `text/xs/semibold`.
- Body: `text/sm/normal` and `text/sm/medium`.
- Section title: `heading/md/medium`.
- Report title: `heading/2xl`.

## Layout

- Desktop canvas: `1140px`.
- Narrative measure: `800px`.
- Top bar: `48px`.
- Outer gutter and main rhythm: `24px`.
- Spacing tokens: `space-12` and `space-24`.
- Dense comparison charts occupy full-width report blocks and stack vertically on narrow screens.

## Elevation & Depth

- Use `elevation/01` only for the main report cards and source popovers.
- Hierarchy comes primarily from spacing, border, and typography rather than heavy shadows.

## Shapes

- Cards and menus use `corner-radius/cr-24` consistently.
- Tables remain rectangular within the containing rounded report block.

## Components

- `top-bar`: report identity and generated timestamp.
- `metric-card`: one headline metric plus directly related comparison badges.
- `report-block`: one visible section heading and one reader-facing job.
- `chart-block`: native chart with title, subtitle, source affordance, and semantic data table.
- `table-list`: exact model, feature, and validation lookup.
- `popover-menu`: keyboard-accessible source detail.

## Do's and Don'ts

- Do lead with the two-quarter limitation and preserve a visible zero reference for signed returns.
- Do keep cumulative return, quarterly return, and Rank IC as separate analytical questions.
- Do retain source metadata and semantic tables for auditability.
- Do customize by changing the canonical artifact and rebuilding with the packaged renderer.
- Don't imply statistical significance or stable model superiority.
- Don't use line charts for the two isolated test periods.
- Don't upload the raw stock-level input file to the public report repository.
