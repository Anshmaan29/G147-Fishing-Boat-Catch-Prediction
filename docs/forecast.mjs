export function predictCatch(model, trip) {
  let prediction = model.intercept;
  for (const [name, { mean, scale, weight }] of Object.entries(model.numeric)) {
    prediction += ((trip[name] - mean) / scale) * weight;
  }
  for (const [name, weights] of Object.entries(model.categorical)) {
    prediction += Object.hasOwn(weights, trip[name]) ? weights[trip[name]] : 0;
  }
  return prediction;
}

function setup() {
  const form = document.querySelector("#trip-form");
  const status = document.querySelector("#model-status");
  const submit = document.querySelector("#predict");
  const sample = document.querySelector("#sample");
  const download = document.querySelector("#download");
  const estimate = document.querySelector("#catch");
  const note = document.querySelector("#receipt-note");
  const error = document.querySelector("#form-error");
  const summary = {
    boat: document.querySelector("#receipt-boat"),
    harbour: document.querySelector("#receipt-harbour"),
    duration: document.querySelector("#receipt-duration"),
    wave: document.querySelector("#receipt-wave"),
  };
  const catchFormat = new Intl.NumberFormat("en-IN", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  let model;
  let receipt;

  async function loadModel() {
    status.textContent = "Loading model…";
    const response = await fetch(new URL("./model.json", import.meta.url));
    if (!response.ok) throw new Error("The model file could not be loaded.");
    model = await response.json();
    status.textContent = "Model ready";
    return model;
  }

  function clearReceipt(message = "Run a forecast to print the estimate here.") {
    receipt = undefined;
    for (const item of Object.values(summary)) item.textContent = "…";
    estimate.textContent = "…";
    note.textContent = message;
    download.disabled = true;
    error.hidden = true;
  }

  sample.addEventListener("click", () => {
    form.reset();
    clearReceipt();
  });

  form.addEventListener("input", () => {
    if (receipt) clearReceipt("Trip changed. Run a new forecast.");
    error.hidden = true;
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearReceipt();
    submit.disabled = true;

    try {
      const fitted = model ?? await loadModel();
      const trip = Object.fromEntries(new FormData(form));
      for (const name of Object.keys(fitted.numeric)) {
        trip[name] = form.elements.namedItem(name).valueAsNumber;
      }
      const prediction = predictCatch(fitted, trip);
      if (!Number.isFinite(prediction) || prediction < 0) {
        throw new Error("The model could not estimate a valid catch. Check the trip values.");
      }

      const boat = form.elements.namedItem("boat").selectedOptions[0].text;
      summary.boat.textContent = boat;
      summary.harbour.textContent = trip.harbour;
      summary.duration.textContent = trip.trip_hours + " h";
      summary.wave.textContent = trip.wave_height_m + " m";
      estimate.textContent = catchFormat.format(prediction);
      note.textContent = "Planning estimate for this trip.";
      receipt = [
        "Kochi Fishery | Forecast receipt",
        "G147 / MP211",
        "",
        "Boat: " + boat,
        "Harbour: " + trip.harbour,
        "Trip duration: " + trip.trip_hours + " h",
        "Distance from shore: " + trip.distance_from_shore_km + " km",
        "Crew size: " + trip.crew,
        "Average wave height: " + trip.wave_height_m + " m",
        "Water temperature: " + trip.water_temp_c + " °C",
        "Net length: " + trip.net_length_m + " m",
        "",
        "Estimated catch: " + estimate.textContent + " kg",
        "Model: Ridge Regression",
      ].join("\n");
      download.disabled = false;
      if (matchMedia("(max-width: 800px)").matches) {
        document.querySelector(".result").scrollIntoView({ block: "nearest" });
      }
    } catch (failure) {
      if (!model) status.textContent = "Model unavailable";
      error.textContent = model ? failure.message : "The model could not load. Try estimating again.";
      error.hidden = false;
    } finally {
      submit.disabled = false;
    }
  });

  download.addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([receipt], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "kochi-catch-forecast.txt";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  sample.disabled = false;
  loadModel()
    .catch(() => { status.textContent = "Model unavailable"; })
    .finally(() => { submit.disabled = false; });
}

if (typeof document !== "undefined") setup();
