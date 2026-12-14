// ScrapBench look: every color, font, line style and timing the page and the 3D scene use.
// Change values here, reload the page. `PALETTE` picks one of the palettes below.

const PALETTE = "lime"; // "lime", "green" or "amber"

const PALETTES = {
  lime: {
    background: "#041a02",
    line: "#8fd23a",       // town, stalls, HUD frames
    lineDim: "#2f6a0a",    // ground grid, ghost parts
    text: "#9cdc3a",
    textDim: "#5c9a28",
    good: "#8fd23a",       // solid lines
    worn: "#fff27a",       // dashed lines
    broken: "#ff3b3b",     // flickering red lines
    you: "#8fd23a",        // your tank in battle
    bot: "#ff8a3b",        // the bot tank
    shot: "#ffffff",
    alert: "#ff3b3b",
    explain: "#8fe9ff",
    panel: "rgba(5, 34, 3, 0.86)",
    glow: "rgba(120, 210, 30, 0.45)", // text glow in the HUD
  },
  green: {
    background: "#000000",
    line: "#39ff6a",       // town, stalls, HUD frames
    lineDim: "#0f5a24",    // ground grid, ghost parts
    text: "#5dff86",
    textDim: "#2f9c52",
    good: "#39ff6a",       // solid lines
    worn: "#d8ff5c",       // dashed lines
    broken: "#ff3b3b",     // flickering red lines
    you: "#39ff6a",        // your tank in battle
    bot: "#ff8a3b",        // the bot tank
    shot: "#ffffff",
    alert: "#ff3b3b",
    explain: "#8fe9ff",
    panel: "rgba(0, 18, 6, 0.82)",
    glow: "rgba(57, 255, 106, 0.45)", // text glow in the HUD
  },
  amber: {
    background: "#000000",
    line: "#ffb000",
    lineDim: "#5c3d00",
    text: "#ffc233",
    textDim: "#a87400",
    good: "#ffb000",
    worn: "#fff1a8",
    broken: "#ff3b3b",
    you: "#ffb000",
    bot: "#ff5f1f",
    shot: "#ffffff",
    alert: "#ff3b3b",
    explain: "#ffe28a",
    panel: "rgba(20, 12, 0, 0.82)",
    glow: "rgba(255, 176, 0, 0.45)",
  },
};

export const THEME = {
  colors: PALETTES[PALETTE],

  fonts: {
    // Loaded from Google Fonts; change both lines to swap the font.
    url: "https://fonts.googleapis.com/css2?family=VT323&display=swap",
    hud: '"VT323", "Courier New", monospace',
    hudSize: "20px",
    labelSize: "17px",
  },

  lines: {
    dashSize: 0.12,          // worn parts
    gapSize: 0.09,
    brokenFlickerHz: 9,      // how fast broken parts flicker
    brokenMinOpacity: 0.15,
    ghostOpacity: 0.22,      // missing tank parts
    ownedOpacity: 0.55,      // parts you hold but have not built in
    gridOpacity: 0.16,
  },

  glow: {
    strength: 0.7,           // bloom around every line
    radius: 0.3,
    threshold: 0.05,
  },

  timing: {
    flySeconds: 0.9,         // an item crossing the town
    shotSeconds: 0.25,       // one battle shot crossing the arena
    hitSeconds: 0.18,        // the flash and shake where it lands
    battleIntroSeconds: 1.2, // tanks rolling into the arena
  },
};
