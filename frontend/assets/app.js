import { api } from "./api.js";

const canvas = document.querySelector("#hospital");
const context = canvas.getContext("2d");
const ui = {
  connection: document.querySelector("#connection-indicator"),
  connectionLabel: document.querySelector("#connection-label"),
  allocator: document.querySelector("#allocator-status"),
  bubble: document.querySelector("#agent-message"),
  invalidated: document.querySelector("#invalidated-banner"),
  cycle: document.querySelector("#cycle-status"),
  action: document.querySelector("#current-action"),
  patients: document.querySelector("#patient-count"),
  resources: document.querySelector("#resource-count"),
  risks: document.querySelector("#risk-count"),
  journal: document.querySelector("#journal"),
  journalCount: document.querySelector("#journal-count"),
  speed: document.querySelector("#speed"),
  speedValue: document.querySelector("#speed-value"),
  tooltip: document.querySelector("#scene-tooltip"),
  trace: document.querySelector("#inference-trace"),
  details: document.querySelector("#entity-details"),
};
const interactionControls = document.querySelectorAll(
  ".game-controls button, .game-controls input, .event-buttons button",
);

const world = { width: 1000, height: 610 };
const roomCanvas = document.createElement("canvas");
roomCanvas.width = world.width;
roomCanvas.height = world.height;
const roomContext = roomCanvas.getContext("2d");
let roomIsDrawn = false;
let state = null;
let animation = null;
let animationFrame = 0;
let paused = false;
let autoTimer = null;
let stepTimer = null;
let pollTimer = null;
let busy = false;
let scenarioRunning = false;
let selectedEntity = null;
let hitTargets = [];
let hoveredEntity = null;
let frameScheduled = false;
let lastAnimationKey = null;

const riskOrder = { low: 0, medium: 1, high: 2, critical: 3 };
const colors = {
  ink: "#35514a",
  muted: "#778b83",
  green: "#49a979",
  greenLight: "#d8eee0",
  blue: "#61a6d8",
  blueLight: "#deeff8",
  orange: "#e7a04d",
  orangeLight: "#faebd8",
  red: "#e66e69",
  redLight: "#ffebe7",
  gray: "#a9b5b0",
  white: "#ffffff",
  floor: "#e9f4ed",
  wall: "#d8e9df",
  line: "#d4e5da",
};

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  context.setTransform(canvas.width / world.width, 0, 0, canvas.height / world.height, 0, 0);
  draw();
}

function resourcePosition(resource, index) {
  const resources = state?.environment?.resources ?? [];
  const sameType = resources.filter((entry) => entry.type === resource.type);
  const offset = Math.max(0, sameType.findIndex((entry) => entry.id === resource.id));
  if (resource.type === "icu_bed") return { x: 750, y: 238 + offset * 112 };
  if (resource.type === "emergency_bed") return { x: 750, y: 425 + offset * 86 };
  return { x: 550 + (index % 2) * 112, y: 450 + Math.floor(index / 2) * 75 };
}

function patientPosition(patient, index, sourceState = state) {
  const environment = sourceState?.environment;
  if (!environment) return { x: 200 + (index % 3) * 65, y: 240 + Math.floor(index / 3) * 65 };
  const bed = environment.resources.find((resource) =>
    patient.assigned_resource_ids.includes(resource.id),
  );
  if (bed) {
    const position = resourcePosition(bed, environment.resources.indexOf(bed));
    return { x: position.x + 70, y: position.y + 35 };
  }
  return {
    x: 265 + (index % 3) * 65,
    y: 225 + Math.floor(index / 3) * 105,
  };
}

function staffPosition(staff, index, sourceState = state) {
  const patient = sourceState.environment.patients.find((entry) =>
    entry.assigned_staff_ids.includes(staff.id),
  );
  if (patient) {
    const patientAt = patientPosition(patient, sourceState.environment.patients.indexOf(patient), sourceState);
    return { x: patientAt.x + (index % 2 === 0 ? 34 : -34), y: patientAt.y + 30 };
  }
  return { x: 545 + (index % 3) * 62, y: 285 + Math.floor(index / 3) * 82 };
}

function addHitTarget(type, id, x, y, radius, label) {
  hitTargets.push({ type, id, x, y, radius, label });
}

function roundedRect(ctx, x, y, width, height, radius, fill, stroke = null) {
  ctx.beginPath();
  ctx.roundRect(x, y, width, height, radius);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

function drawRoom() {
  if (!roomIsDrawn) {
    roomContext.fillStyle = colors.floor;
    roomContext.fillRect(0, 0, world.width, world.height);

    roomContext.strokeStyle = "#dcece2";
    roomContext.lineWidth = 1;
    for (let x = 20; x < world.width; x += 38) {
      for (let y = 16; y < world.height; y += 38) {
        roomContext.beginPath();
        roomContext.arc(x, y, 1.1, 0, Math.PI * 2);
        roomContext.stroke();
      }
    }

    roundedRect(roomContext, 25, 115, 430, 460, 24, "#f5faf6", "#d0e3d6");
    roundedRect(roomContext, 480, 115, 490, 460, 24, "#f2f8f4", "#d0e3d6");
    roomContext.fillStyle = colors.ink;
    roomContext.font = "700 14px 'Segoe UI', sans-serif";
    roomContext.fillText("SALLE D’ATTENTE", 48, 147);
    roomContext.fillText("ZONE DE SOINS", 505, 147);

    roundedRect(roomContext, 55, 170, 100, 54, 15, "#ffffff", "#dbe9df");
    roomContext.fillStyle = colors.green;
    roomContext.font = "700 10px 'Segoe UI', sans-serif";
    roomContext.fillText("ENTRÉE", 82, 202);
    roomContext.beginPath();
    roomContext.moveTo(163, 198);
    roomContext.lineTo(199, 198);
    roomContext.lineTo(188, 190);
    roomContext.moveTo(199, 198);
    roomContext.lineTo(188, 206);
    roomContext.strokeStyle = "#79b994";
    roomContext.lineWidth = 3;
    roomContext.stroke();

    for (let i = 0; i < 9; i += 1) {
      const x = 246 + (i % 3) * 65;
      const y = 196 + Math.floor(i / 3) * 105;
      roundedRect(roomContext, x, y, 38, 31, 10, "#dcebe1");
      roomContext.beginPath();
      roomContext.arc(x + 19, y + 3, 10, Math.PI, 0);
      roomContext.strokeStyle = "#b8d5c2";
      roomContext.lineWidth = 4;
      roomContext.stroke();
    }

    roundedRect(roomContext, 505, 165, 190, 75, 15, "#e4f1f8", "#cfe4ef");
    roomContext.fillStyle = colors.blue;
    roomContext.font = "700 11px 'Segoe UI', sans-serif";
    roomContext.fillText("POSTE DE SOINS", 522, 190);
    roomContext.fillStyle = "#829a9e";
    roomContext.font = "10px 'Segoe UI', sans-serif";
    roomContext.fillText("Personnel · équipements", 522, 211);

    roomContext.fillStyle = "#d5e8dc";
    roomContext.fillRect(455, 290, 25, 90);
    roomContext.fillStyle = "#f7fbf8";
    roomContext.fillRect(458, 305, 19, 58);
    roomContext.strokeStyle = "#91b69d";
    roomContext.lineWidth = 2;
    roomContext.strokeRect(458, 305, 19, 58);
    roomContext.fillStyle = "#698a75";
    roomContext.beginPath();
    roomContext.arc(472, 335, 2, 0, Math.PI * 2);
    roomContext.fill();
    roomIsDrawn = true;
  }
  context.drawImage(roomCanvas, 0, 0);
}

function drawBed(resource, index, time) {
  const position = resourcePosition(resource, index);
  const unavailable = !resource.available;
  const occupiedBy = state.environment.patients.find((patient) =>
    patient.assigned_resource_ids.includes(resource.id),
  );
  let reservedNow =
    animation?.resourceId === resource.id &&
    (animation.kind === "reservation" || animation.kind === "bed_assignment");
  if (
    reservedNow &&
    (animation.pausedAt ?? time) - animation.startedAt >= animation.duration
  ) {
    animation = null;
    reservedNow = false;
  }
  const active = occupiedBy || reservedNow;
  const outOfService = unavailable && !occupiedBy;
  const fill = outOfService ? "#fff0ed" : active ? "#dcedf7" : colors.greenLight;
  const stroke = outOfService ? colors.red : active ? colors.blue : colors.green;
  const glow = reservedNow ? 0.12 + (Math.sin(time / 120) + 1) * 0.12 : 0;

  if (glow) {
    context.save();
    context.globalAlpha = glow;
    roundedRect(context, position.x - 9, position.y - 10, 158, 91, 20, colors.blue);
    context.restore();
  }

  context.save();
  context.shadowColor = "rgb(51 83 66 / 14%)";
  context.shadowBlur = 10;
  context.shadowOffsetY = 4;
  roundedRect(context, position.x, position.y, 138, 72, 15, fill, stroke);
  context.restore();
  roundedRect(context, position.x + 8, position.y + 8, 122, 56, 12, "#f9fcfa", "#dce9e0");
  roundedRect(context, position.x + 12, position.y + 15, 25, 39, 8, "#e5eff0", "#d6e4e3");
  roundedRect(context, position.x + 40, position.y + 12, 80, 48, 10, outOfService ? "#f8e1dd" : active ? "#c9e2f0" : "#eef5ef");
  roundedRect(context, position.x + 10, position.y + 5, 120, 5, 3, stroke);
  context.fillStyle = stroke;
  context.fillRect(position.x + 5, position.y + 10, 4, 49);
  context.fillRect(position.x + 129, position.y + 10, 4, 49);

  const isIcu = resource.type === "icu_bed";
  if (isIcu) {
    const monitorX = position.x - 71;
    const monitorY = position.y + 12;
    roundedRect(context, monitorX, monitorY, 62, 46, 8, "#314b4a", outOfService ? colors.red : "#81cda2");
    roundedRect(context, monitorX + 5, monitorY + 5, 52, 34, 5, "#182c30");
    context.save();
    context.beginPath();
    context.rect(monitorX + 7, monitorY + 7, 48, 29);
    context.clip();
    context.strokeStyle = outOfService ? "#ef716c" : "#69e0ac";
    context.lineWidth = 1.5;
    context.beginPath();
    context.moveTo(monitorX + 7, monitorY + 24);
    for (let x = 0; x < 47; x += 1) {
      const phase = (x + time / 20) % 46;
      const peak = occupiedBy && phase > 13 && phase < 18
        ? Math.sin((phase - 13) / 5 * Math.PI) * 11
        : 0;
      context.lineTo(monitorX + 7 + x, monitorY + 24 - peak);
    }
    context.stroke();
    context.restore();
    context.fillStyle = "#e0f6e8";
    context.font = "700 7px 'Segoe UI', sans-serif";
    context.fillText(
      outOfService ? "OFF" : occupiedBy ? "ECG · ON" : "STANDBY",
      monitorX + 9,
      monitorY + 44,
    );
    context.fillStyle = "#a9b5b0";
    context.fillRect(monitorX + 26, monitorY + 46, 10, 9);
  }

  if (outOfService) {
    context.strokeStyle = colors.red;
    context.lineWidth = 4;
    context.beginPath();
    context.moveTo(position.x + 46, position.y + 15);
    context.lineTo(position.x + 96, position.y + 56);
    context.moveTo(position.x + 96, position.y + 15);
    context.lineTo(position.x + 46, position.y + 56);
    context.stroke();
  }

  context.fillStyle = colors.ink;
  context.font = "700 10px 'Segoe UI', sans-serif";
  context.fillText(resource.id, position.x + 2, position.y + 88);
  context.fillStyle = outOfService ? colors.red : active ? colors.blue : colors.green;
  context.font = "9px 'Segoe UI', sans-serif";
  context.fillText(
    outOfService ? "Indisponible" : occupiedBy ? `${occupiedBy.id} · Occupé` : reservedNow ? `${animation.patientId} · Réservé` : "Disponible",
    position.x + 33,
    position.y + 88,
  );
  addHitTarget(
    "resource",
    resource.id,
    position.x + 67,
    position.y + 36,
    70,
    `${resource.id} · ${outOfService ? "indisponible" : occupiedBy ? `occupé par ${occupiedBy.id}` : "disponible"}`,
  );
  if (selectedEntity?.type === "resource" && selectedEntity.id === resource.id) {
    context.strokeStyle = "#244f42";
    context.lineWidth = 2;
    context.setLineDash([4, 3]);
    context.strokeRect(position.x - 4, position.y - 4, 146, 80);
    context.setLineDash([]);
  }
}

const civilianColors = ["#e3a06a", "#b981a0", "#75a8a2", "#dbbd69"];

function drawPerson(x, y, options = {}) {
  const {
    role = "patient",
    color = "#d49365",
    time = performance.now(),
    walking = false,
    angle = 0,
    lying = false,
    critical = false,
    seated = false,
    calling = false,
    name = "",
  } = options;
  const phase = time / (walking ? 85 : 520) + (name.length || 0);
  const stride = walking ? Math.sin(phase) * 4 : Math.sin(phase) * 0.7;
  const breath = Math.sin(time / 420 + (name.length || 0)) * 0.8;
  const shake = critical ? Math.sin(time / 23) * 1.4 : 0;
  const isDoctor = role === "doctor";
  const isNurse = role === "nurse";

  context.save();
  context.translate(x + shake, y + breath * (lying ? 0.3 : 1));
  context.rotate(angle);
  if (lying) context.rotate(-Math.PI / 2);
  context.lineCap = "round";
  context.lineJoin = "round";

  context.fillStyle = "rgb(34 61 48 / 12%)";
  context.beginPath();
  context.ellipse(0, 12, 14, 5, 0, 0, Math.PI * 2);
  context.fill();

  const skin = "#edc2a0";
  const torso = isDoctor ? "#fffdf8" : isNurse ? "#4797c5" : color;
  const limb = isDoctor ? "#f5f3ec" : isNurse ? "#347fae" : "#53606a";

  context.strokeStyle = limb;
  context.lineWidth = 5;
  context.beginPath();
  if (seated && !lying) {
    context.moveTo(-4, 10);
    context.lineTo(-8, 18);
    context.lineTo(-3, 21 + stride);
    context.moveTo(4, 10);
    context.lineTo(8, 18);
    context.lineTo(11, 21 - stride);
  } else {
    context.moveTo(-4, 10);
    context.lineTo(-5 - stride, 20);
    context.lineTo(-6 + stride, 28);
    context.moveTo(4, 10);
    context.lineTo(5 + stride, 20);
    context.lineTo(6 - stride, 28);
  }
  context.stroke();

  context.fillStyle = "#52646a";
  roundedRect(context, -9, 26 + stride, 7, 3, 2, "#52646a");
  roundedRect(context, 2, 26 - stride, 7, 3, 2, "#52646a");

  context.strokeStyle = limb;
  context.lineWidth = 4.5;
  context.beginPath();
  context.moveTo(-7, -1 + breath);
  context.lineTo(-12 + stride, 7);
  context.lineTo(-13 + stride, 12);
  context.moveTo(7, -1 + breath);
  context.lineTo(12 - stride, 7);
  context.lineTo(13 - stride, 12);
  context.stroke();
  if (calling) {
    context.beginPath();
    context.moveTo(-12, 6);
    context.lineTo(-17, -7);
    context.lineTo(-11, -16);
    context.strokeStyle = limb;
    context.stroke();
  }

  context.fillStyle = torso;
  context.strokeStyle = isDoctor ? "#d8d8d0" : isNurse ? "#347fae" : "#ffffff";
  context.lineWidth = 1;
  context.beginPath();
  context.roundRect(-8, -4 + breath, 16, 18, 6);
  context.fill();
  context.stroke();

  if (isDoctor) {
    context.strokeStyle = "#567c80";
    context.lineWidth = 1.5;
    context.beginPath();
    context.moveTo(-3, 0);
    context.lineTo(-3, 8);
    context.quadraticCurveTo(0, 12, 3, 8);
    context.lineTo(3, 0);
    context.stroke();
    context.beginPath();
    context.arc(0, 8, 2.2, 0, Math.PI * 2);
    context.stroke();
  } else if (isNurse) {
    roundedRect(context, -3, -3, 6, 8, 2, "#e8f4fa");
    context.fillStyle = "#3983ae";
    context.fillRect(-1, -2, 2, 6);
  } else {
    context.fillStyle = "#f4e3d3";
    context.beginPath();
    context.moveTo(0, -3);
    context.lineTo(3, 2);
    context.lineTo(0, 8);
    context.lineTo(-3, 2);
    context.closePath();
    context.fill();
  }

  context.fillStyle = skin;
  context.beginPath();
  context.arc(0, -11, 8, 0, Math.PI * 2);
  context.fill();
  context.fillStyle = isDoctor || isNurse ? "#594c45" : "#554239";
  context.beginPath();
  context.arc(0, -13, 8, Math.PI, Math.PI * 2);
  context.lineTo(7, -10);
  context.quadraticCurveTo(0, -15, -7, -10);
  context.closePath();
  context.fill();
  if (isDoctor) {
    context.fillStyle = "#fff";
    context.fillRect(-8, -19, 16, 3);
    context.fillRect(-5, -23, 10, 4);
    context.strokeStyle = "#d9d7d0";
    context.lineWidth = 1;
    context.strokeRect(-5, -23, 10, 4);
  } else if (isNurse) {
    roundedRect(context, -8, -20, 16, 4, 2, "#ffffff");
    context.fillStyle = "#df6f6a";
    context.fillRect(-1, -20, 2, 4);
    context.fillRect(-3, -19, 6, 2);
  }
  context.fillStyle = "#4b4945";
  context.beginPath();
  context.arc(-2.5, -10, 0.8, 0, Math.PI * 2);
  context.arc(2.5, -10, 0.8, 0, Math.PI * 2);
  context.fill();
  context.strokeStyle = "#a9655b";
  context.lineWidth = 0.8;
  context.beginPath();
  context.arc(0, -8, 2, 0.2, Math.PI - 0.2);
  context.stroke();
  context.restore();
}

function activePosition(entityId, fallback, time) {
  if (!animation || animation.entityId !== entityId) return { ...fallback, walking: false, angle: 0 };
  const now = animation.pausedAt ?? time;
  const progress = Math.min(1, Math.max(0, (now - animation.startedAt) / animation.duration));
  const path = animation.path;
  const lengths = path.slice(1).map((point, index) => {
    const previous = path[index];
    return Math.hypot(point.x - previous.x, point.y - previous.y);
  });
  const total = lengths.reduce((sum, length) => sum + length, 0);
  let distance = total * progress;
  let segment = 0;
  while (segment < lengths.length - 1 && distance > lengths[segment]) {
    distance -= lengths[segment];
    segment += 1;
  }
  const from = path[segment];
  const to = path[segment + 1] ?? from;
  const ratio = lengths[segment] ? Math.min(1, distance / lengths[segment]) : 1;
  if (progress >= 1) {
    animation = null;
    return { ...fallback, walking: false, angle: 0 };
  }
  return {
    x: from.x + (to.x - from.x) * ratio,
    y: from.y + (to.y - from.y) * ratio,
    walking: true,
    angle: Math.atan2(from.x - to.x, to.y - from.y),
  };
}

function patientWaitingForIcu(patient) {
  const needsIcu = state?.inference?.conclusions?.some(
    (fact) =>
      fact.predicate === "RequiresICU" &&
      fact.arguments.includes(patient.id),
  );
  const assignedIcu = state?.environment?.resources?.some(
    (resource) =>
      resource.type === "icu_bed" &&
      patient.assigned_resource_ids.includes(resource.id),
  );
  return Boolean(needsIcu && !assignedIcu);
}

function drawPatient(patient, index, time) {
  const target = patientPosition(patient, index);
  const movement = activePosition(patient.id, target, time);
  const prediction = state.predictions
    .filter((item) => item.patient_id === patient.id)
    .sort((a, b) => riskOrder[b.risk_level] - riskOrder[a.risk_level])[0];
  const critical = prediction?.risk_level === "critical";
  const bed = state.environment.resources.find((resource) =>
    patient.assigned_resource_ids.includes(resource.id),
  );
  const badgeColor = critical || prediction?.risk_level === "high"
    ? colors.red
    : prediction?.risk_level === "medium"
      ? colors.orange
      : colors.green;

  if (critical) {
    const pulse = (Math.sin(time / 180) + 1) * 0.5;
    context.save();
    context.globalAlpha = 0.1 + pulse * 0.13;
    context.beginPath();
    context.arc(movement.x, movement.y, 29 + pulse * 4, 0, Math.PI * 2);
    context.fillStyle = colors.red;
    context.fill();
    context.restore();
  }

  drawPerson(movement.x, movement.y, {
    role: "patient",
    color: civilianColors[index % civilianColors.length],
    time,
    walking: movement.walking,
    angle: movement.walking ? movement.angle : 0,
    lying: Boolean(bed && !movement.walking),
    seated: !bed && patient.status === "waiting" && !movement.walking,
    critical,
    calling: critical && !bed && Math.sin(time / 360) > 0.88,
    name: patient.id,
  });
  if (selectedEntity?.type === "patient" && selectedEntity.id === patient.id) {
    context.strokeStyle = "#244f42";
    context.lineWidth = 2;
    context.setLineDash([4, 3]);
    context.beginPath();
    context.arc(movement.x, movement.y, 31, 0, Math.PI * 2);
    context.stroke();
    context.setLineDash([]);
  }

  roundedRect(context, movement.x - 37, movement.y - 51, 74, 19, 8, badgeColor);
  context.fillStyle = "#fff";
  context.font = "700 9px 'Segoe UI', sans-serif";
  const badgeText = patientWaitingForIcu(patient)
    ? "ATTENTE ICU"
    : prediction
      ? `${prediction.risk_level.toUpperCase()} ${(prediction.probability * 100).toFixed(0)}%`
      : "EN ATTENTE";
  context.textAlign = "center";
  context.fillText(badgeText, movement.x, movement.y - 38);
  context.fillStyle = colors.ink;
  context.font = "700 10px 'Segoe UI', sans-serif";
  context.fillText(patient.id, movement.x, movement.y + (bed ? 35 : 40));
  context.textAlign = "left";

  if (!bed && patient.symptoms?.length) {
    const symptoms = patient.symptoms.slice(0, 2).join(", ");
    const width = Math.min(138, Math.max(82, symptoms.length * 5));
    roundedRect(context, movement.x - width / 2, movement.y + 47, width, 20, 7, "#fff", "#e2ebe5");
    context.fillStyle = colors.muted;
    context.font = "8px 'Segoe UI', sans-serif";
    context.textAlign = "center";
    context.fillText(symptoms, movement.x, movement.y + 60);
    context.textAlign = "left";
  }

  const probability = prediction ? `${Math.round(prediction.probability * 100)}%` : "—";
  addHitTarget(
    "patient",
    patient.id,
    movement.x,
    movement.y,
    30,
    `${patient.id} · ${prediction?.risk_level ?? patient.status} · ${probability}`,
  );
}

function drawStaff(staff, index, time) {
  const target = staffPosition(staff, index);
  const movement = activePosition(staff.id, target, time);
  const isDoctor = staff.role.toLowerCase() === "doctor";
  const assignedPatients = state.environment.patients.some((patient) =>
    patient.assigned_staff_ids.includes(staff.id),
  );
  if (!staff.available && !assignedPatients) {
    context.strokeStyle = colors.red;
    context.lineWidth = 3;
    context.beginPath();
    context.arc(movement.x, movement.y, 23, 0, Math.PI * 2);
    context.stroke();
  }
  drawPerson(movement.x, movement.y, {
    role: isDoctor ? "doctor" : "nurse",
    time,
    walking: movement.walking,
    angle: movement.angle,
    name: staff.id,
  });
  if (selectedEntity?.type === "staff" && selectedEntity.id === staff.id) {
    context.strokeStyle = "#244f42";
    context.lineWidth = 2;
    context.setLineDash([4, 3]);
    context.beginPath();
    context.arc(movement.x, movement.y, 25, 0, Math.PI * 2);
    context.stroke();
    context.setLineDash([]);
  }
  context.fillStyle = colors.ink;
  context.font = "700 9px 'Segoe UI', sans-serif";
  context.textAlign = "center";
  context.fillText(staff.id, movement.x, movement.y + 38);
  context.fillStyle = !staff.available && !assignedPatients
    ? colors.red
    : assignedPatients
      ? colors.blue
      : colors.green;
  context.beginPath();
  context.arc(movement.x + 15, movement.y - 20, 4, 0, Math.PI * 2);
  context.fill();
  context.textAlign = "left";
  addHitTarget(
    "staff",
    staff.id,
    movement.x,
    movement.y,
    24,
    `${staff.name} · ${staff.role} · ${!staff.available && !assignedPatients ? "indisponible" : assignedPatients ? "occupé" : "disponible"}`,
  );
}

function draw(time = performance.now()) {
  hitTargets = [];
  if (!state?.environment) {
    context.clearRect(0, 0, world.width, world.height);
    drawRoom();
    return;
  }
  drawRoom();
  state.environment.resources.forEach((resource, index) => drawBed(resource, index, time));
  state.environment.staff.forEach((staff, index) => drawStaff(staff, index, time));
  state.environment.patients.forEach((patient, index) => drawPatient(patient, index, time));
  if (animation || state.environment.patients.length || state.environment.staff.length) {
    if (!frameScheduled) {
      frameScheduled = true;
      animationFrame = requestAnimationFrame((nextTime) => {
        frameScheduled = false;
        draw(nextTime);
      });
    }
  }
}

function animationPath(from, to, route) {
  const points = [from, ...route, to];
  return points.filter((point, index) => {
    const previous = points[index - 1];
    return !previous || Math.hypot(point.x - previous.x, point.y - previous.y) > 1;
  });
}

function beginActionAnimation(previous, next) {
  const execution = next.last_execution;
  if (!execution?.action_id || execution.status === "invalidated" || execution.status === "failed") {
    animation = null;
    return;
  }
  const action = next.plan?.actions?.find((item) => item.action_id === execution.action_id);
  if (!action?.patient_id) return;
  const patient = next.environment.patients.find((item) => item.id === action.patient_id);
  const oldPatient = previous.environment.patients.find((item) => item.id === action.patient_id);
  if (!patient || !oldPatient) return;

  const type = action.action_type.toLowerCase();
  const oldPatientPosition = patientPosition(
    oldPatient,
    previous.environment.patients.indexOf(oldPatient),
    previous,
  );
  const newPatientPosition = patientPosition(
    patient,
    next.environment.patients.indexOf(patient),
    next,
  );

  if (type === "assigndoctor" || type === "assignnurse") {
    const staffId = action.staff_id;
    const staff = next.environment.staff.find((item) => item.id === staffId);
    if (!staff) return;
    const oldStaff = previous.environment.staff.find((item) => item.id === staffId);
    const from = oldStaff
      ? staffPosition(oldStaff, previous.environment.staff.indexOf(oldStaff), previous)
      : { x: 545, y: 285 };
    const to = staffPosition(staff, next.environment.staff.indexOf(staff), next);
    const approach = { x: oldPatientPosition.x + 34, y: oldPatientPosition.y + 28 };
    animation = {
      kind: "staff_walk",
      entityId: staffId,
      patientId: patient.id,
      path: animationPath(from, to, [
        { x: 510, y: from.y },
        { x: 465, y: 335 },
        { x: 440, y: 335 },
        { x: 440, y: approach.y },
        approach,
      ]),
      startedAt: performance.now(),
      duration: 1700 / (next.speed || 1),
    };
    return;
  }

  if (
    action.resource_id &&
    (type === "reserveicubed" ||
      type === "assignemergencybed" ||
      type === "transfertoicu")
  ) {
    const resource = next.environment.resources.find((item) => item.id === action.resource_id);
    if (!resource) return;
    animation = {
      kind: "bed_assignment",
      entityId: patient.id,
      patientId: patient.id,
      resourceId: resource.id,
      path: animationPath(oldPatientPosition, newPatientPosition, [
        { x: 425, y: oldPatientPosition.y },
        { x: 438, y: oldPatientPosition.y },
        { x: 438, y: 335 },
        { x: 465, y: 335 },
        { x: 515, y: 335 },
        { x: 700, y: 335 },
        { x: 700, y: newPatientPosition.y },
      ]),
      startedAt: performance.now(),
      duration: 1900 / (next.speed || 1),
    };
    return;
  }

  if (action.resource_id) {
    const resource = next.environment.resources.find((item) => item.id === action.resource_id);
    if (!resource) return;
    animation = {
      kind: "reservation",
      entityId: `resource:${resource.id}`,
      patientId: patient.id,
      resourceId: resource.id,
      startedAt: performance.now(),
      duration: 1300 / (next.speed || 1),
    };
  }
}

function appendDetail(container, label, value) {
  const row = document.createElement("div");
  row.className = "detail-row";
  const term = document.createElement("span");
  term.className = "detail-label";
  term.textContent = label;
  const content = document.createElement("strong");
  content.textContent = value === undefined || value === null || value === "" ? "—" : String(value);
  row.append(term, content);
  container.append(row);
}

function renderEntityDetails() {
  ui.details.replaceChildren();
  if (!state || !selectedEntity) {
    ui.details.textContent = "Sélectionne un patient, un membre du personnel ou un équipement.";
    return;
  }
  const { type, id } = selectedEntity;
  const environment = state.environment;
  const facts = state.inference?.conclusions ?? [];

  if (type === "patient") {
    const patient = environment.patients.find((item) => item.id === id);
    if (!patient) return;
    const predictions = state.predictions.filter((item) => item.patient_id === id);
    const latest = [...patient.physiological_history].sort(
      (a, b) => new Date(b.timestamp) - new Date(a.timestamp),
    )[0];
    const needs = facts
      .filter((fact) => fact.arguments.includes(id) && fact.predicate.startsWith("Requires"))
      .map((fact) => `${fact.predicate}(${fact.arguments.join(", ")})`);
    appendDetail(ui.details, "Patient", patient.id);
    appendDetail(ui.details, "État backend", patient.status);
    if (patientWaitingForIcu(patient)) {
      appendDetail(ui.details, "Situation du lit", "En attente d’un lit ICU");
    }
    appendDetail(ui.details, "Âge", `${patient.age} ans`);
    appendDetail(ui.details, "Symptômes", patient.symptoms.join(", "));
    appendDetail(ui.details, "Prédictions ML / DL", predictions.length
      ? predictions.map((item) => `${item.source.toUpperCase()} ${item.risk_level} ${(item.probability * 100).toFixed(1)}%`).join(" · ")
      : "Aucune prédiction");
    appendDetail(ui.details, "Besoins inférés", needs.join(" · ") || "Aucun besoin correspondant");
    appendDetail(ui.details, "Personnel affecté", patient.assigned_staff_ids.join(", "));
    appendDetail(ui.details, "Ressources affectées", patient.assigned_resource_ids.join(", "));
    if (latest) {
      appendDetail(
        ui.details,
        "Dernières mesures",
        `FC ${latest.heart_rate} · TA syst. ${latest.systolic_blood_pressure} · SpO₂ ${latest.oxygen_saturation}% · T ${latest.temperature_celsius}°C${latest.respiratory_rate ? ` · FR ${latest.respiratory_rate}` : ""}`,
      );
      appendDetail(ui.details, "Mesure à", latest.timestamp);
    }
    return;
  }

  if (type === "staff") {
    const staff = environment.staff.find((item) => item.id === id);
    if (!staff) return;
    const assigned = environment.patients
      .filter((patient) => patient.assigned_staff_ids.includes(id))
      .map((patient) => patient.id);
    appendDetail(ui.details, "Personnel", staff.name);
    appendDetail(ui.details, "Identifiant", staff.id);
    appendDetail(ui.details, "Rôle", staff.role);
    appendDetail(ui.details, "Spécialité", staff.specialty);
    appendDetail(
      ui.details,
      "Disponibilité",
      assigned.length ? `Occupé · ${assigned.join(", ")}` : staff.available ? "Disponible" : "Indisponible",
    );
    appendDetail(ui.details, "Patients affectés", assigned.join(", "));
    return;
  }

  const resource = environment.resources.find((item) => item.id === id);
  if (!resource) return;
  const occupants = environment.patients
    .filter((patient) => patient.assigned_resource_ids.includes(id))
    .map((patient) => patient.id);
  appendDetail(ui.details, "Ressource", resource.id);
  appendDetail(ui.details, "Type", resource.type);
  appendDetail(
    ui.details,
    "Disponibilité",
    occupants.length ? `Occupée (${occupants.join(", ")})` : resource.available ? "Disponible" : "Indisponible",
  );
  appendDetail(ui.details, "Patient affecté", occupants.join(", "));
  appendDetail(ui.details, "Compatibilité déclarée", resource.compatible_patient_ids.join(", "));
}

function renderInferenceTrace() {
  ui.trace.replaceChildren();
  const steps = state?.inference?.trace ?? [];
  if (!steps.length) {
    const empty = document.createElement("li");
    empty.textContent = "Aucune trace d’inférence reçue.";
    ui.trace.append(empty);
    return;
  }
  for (const step of steps) {
    const item = document.createElement("li");
    item.textContent = `${step.operation} · ${step.details}`;
    ui.trace.append(item);
  }
}

function renderAllocationTrace() {
  const trace = document.querySelector("#allocation-trace");
  trace.replaceChildren();
  const entries = state?.allocation_trace ?? [];
  if (!entries.length) {
    const empty = document.createElement("li");
    empty.textContent = "Aucune trace d’allocation reçue.";
    trace.append(empty);
    return;
  }
  for (const entry of entries) {
    const item = document.createElement("li");
    item.textContent = entry;
    trace.append(item);
  }
}

function shortAgentMessage(next) {
  const backendError = next.last_execution?.errors?.[0] ?? next.response?.errors?.[0];
  if (backendError) return backendError.message;
  if (next.response?.replanned && next.response?.errors?.length) return next.response.message;
  const criticalPrediction = next.predictions.find((item) => item.risk_level === "critical");
  if (criticalPrediction) {
    const icuFact = next.inference?.conclusions?.find(
      (fact) => fact.predicate === "RequiresICU" && fact.arguments[0] === criticalPrediction.patient_id,
    );
    if (icuFact) {
      const peerPrediction = next.predictions.find(
        (item) =>
          item.patient_id === criticalPrediction.patient_id &&
          item.source !== criticalPrediction.source,
      );
      const mlPrediction = next.predictions.find(
        (item) => item.patient_id === criticalPrediction.patient_id && item.source === "ml",
      );
      const dlPrediction = next.predictions.find(
        (item) => item.patient_id === criticalPrediction.patient_id && item.source === "dl",
      );
      const confidence = peerPrediction && mlPrediction && dlPrediction
        ? ` · ML ${(mlPrediction.probability * 100).toFixed(0)}% · DL ${(dlPrediction.probability * 100).toFixed(0)}%`
        : ` · ${criticalPrediction.source.toUpperCase()} ${(criticalPrediction.probability * 100).toFixed(0)}%`;
      const action = next.pending_actions?.[0];
      const actionText = action
        ? ` · ${action.action_id} ${action.action_type}`
        : "";
      return `${criticalPrediction.patient_id} est critique : lit ICU requis${confidence}${actionText}`;
    }
    return `${criticalPrediction.patient_id} · critique · ${criticalPrediction.source.toUpperCase()} ${(criticalPrediction.probability * 100).toFixed(1)}%`;
  }
  const action = next.pending_actions?.[0];
  if (action) {
    return `${action.action_id} · ${action.action_type}${action.patient_id ? ` · ${action.patient_id}` : ""}`;
  }
  if (next.response?.replanned) return next.response.message;
  return next.response?.message ?? "Simulation prête.";
}

function entityTooltip(target, clientX, clientY) {
  hoveredEntity = target;
  if (!target) {
    ui.tooltip.hidden = true;
    canvas.style.cursor = "default";
    return;
  }
  ui.tooltip.textContent = target.label;
  ui.tooltip.hidden = false;
  canvas.style.cursor = "pointer";
  const bounds = canvas.parentElement.getBoundingClientRect();
  ui.tooltip.style.left = `${Math.max(8, Math.min(clientX - bounds.left + 12, bounds.width - 200))}px`;
  ui.tooltip.style.top = `${Math.max(8, clientY - bounds.top + 10)}px`;
}

function addJournalEntry(entry) {
  const item = document.createElement("li");
  const time = document.createElement("span");
  time.className = "journal-time";
  time.textContent = entry.at
    ? new Date(entry.at).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : "—";
  item.append(time);

  if (entry.event) {
    const eventLine = document.createElement("span");
    eventLine.textContent = `${entry.event.type} · ${entry.event.entity_id}`;
    item.append(eventLine);
  }
  if (entry.message) {
    const message = document.createElement("span");
    message.textContent = entry.message;
    item.append(message);
  }
  for (const step of entry.inference_trace ?? []) {
    const trace = document.createElement("span");
    trace.className = "journal-time";
    trace.textContent = step.details;
    item.append(trace);
  }
  for (const traceLine of entry.allocation_trace ?? []) {
    const trace = document.createElement("span");
    trace.className = "journal-time";
    trace.textContent = traceLine;
    item.append(trace);
  }
  if (entry.execution?.action_id) {
    const action = document.createElement("span");
    action.textContent = `${entry.execution.action_id} · ${entry.execution.status}`;
    item.append(action);
  }
  if (entry.errors) {
    for (const error of entry.errors) {
      const errorLine = document.createElement("span");
      errorLine.textContent = `${error.code}: ${error.message}`;
      item.append(errorLine);
    }
  }
  ui.journal.prepend(item);
}

function renderJournal(entries) {
  ui.journal.replaceChildren();
  for (const entry of entries ?? []) addJournalEntry(entry);
  ui.journalCount.textContent = String(entries?.length ?? 0);
}

function render(next) {
  const old = state;
  const previousRevision = old?.response?.snapshot_revision;
  state = next;
  ui.connection.classList.add("connected");
  ui.connectionLabel.textContent = "Backend connecté";
  ui.allocator.textContent = next.allocator_mode;
  const executionStatus = next.last_execution?.status;
  const unmetCritical = next.response?.errors?.find(
    (error) => error.code === "NO_FEASIBLE_ALLOCATION",
  );
  const validPartialAllocation = Boolean(
    next.response?.replanned &&
      next.plan?.valid &&
      next.allocation?.allocation?.valid &&
      unmetCritical,
  );
  const planInvalidated =
    !validPartialAllocation &&
    (executionStatus === "invalidated" ||
      (next.response?.replanned && !next.plan?.valid));
  const showDecisionNotice = planInvalidated || validPartialAllocation;
  ui.invalidated.hidden = !showDecisionNotice;
  ui.invalidated.classList.toggle("warning", validPartialAllocation);
  const invalidationReason =
    next.last_execution?.errors?.[0]?.message ??
    unmetCritical?.message ??
    next.response?.message;
  ui.invalidated.textContent = executionStatus === "invalidated"
    ? `Plan invalidé : ${invalidationReason ?? "action interrompue"}`
    : validPartialAllocation
      ? `Avertissement · Allocation partielle : ${invalidationReason}`
      : `Plan invalidé : ${invalidationReason ?? "recalcul de l’agent"}`;
  ui.cycle.textContent = next.response?.replanned
    ? "REPLANIFIÉ"
    : next.started
      ? "EN COURS"
      : "EN ATTENTE";
  ui.cycle.classList.toggle("active", next.started && !next.paused);
  ui.cycle.classList.toggle("replanned", Boolean(planInvalidated));
  ui.cycle.classList.toggle("warning", validPartialAllocation);
  ui.patients.textContent = String(next.environment.patients.length);
  ui.resources.textContent = String(next.environment.resources.filter((resource) => resource.available).length);
  ui.risks.textContent = String(next.predictions.filter((prediction) => riskOrder[prediction.risk_level] >= 2).length);
  ui.speed.value = String(next.speed);
  ui.speedValue.textContent = `${next.speed}×`;

  const action = next.pending_actions?.[0];
  ui.action.textContent = action
    ? `${action.action_id} · ${action.action_type}`
    : executionStatus === "failed" || executionStatus === "invalidated"
      ? `${next.last_execution.action_id ?? "Action"} · ${executionStatus}`
      : "Aucune action en attente";
  document.querySelectorAll(".stage").forEach((element, index) => {
    element.classList.toggle("done", index < (next.completed_actions > 0 ? 4 : 3) && next.started);
  });
  ui.bubble.textContent = shortAgentMessage(next);
  renderInferenceTrace();
  renderAllocationTrace();
  renderJournal(next.journal);

  const lastExecution = next.last_execution;
  const replanStarted =
    Boolean(old) &&
    next.response?.replanned &&
    next.response?.snapshot_revision !== previousRevision;
  if (replanStarted || executionStatus === "invalidated") {
    animation = null;
    lastAnimationKey = null;
  }
  const animationKey = lastExecution
    ? `${next.response?.snapshot_revision}:${lastExecution.plan_id}:${lastExecution.action_id}:${lastExecution.state_revision}`
    : null;
  if (
    old?.environment &&
    animationKey &&
    animationKey !== lastAnimationKey &&
    lastExecution.status !== "invalidated" &&
    lastExecution.status !== "failed"
  ) {
    lastAnimationKey = animationKey;
    beginActionAnimation(old, next);
  }
  renderEntityDetails();
  draw();
}

function stopTimers() {
  if (stepTimer) clearTimeout(stepTimer);
  stepTimer = null;
}

function updateInteractionLock() {
  const locked = busy || scenarioRunning;
  interactionControls.forEach((control) => {
    control.disabled = locked;
  });
}

async function fetchAndRender(operation) {
  if (busy) return null;
  busy = true;
  updateInteractionLock();
  try {
    const result = await operation();
    render(result);
    return result;
  } catch (error) {
    ui.bubble.textContent = error.message;
    ui.connectionLabel.textContent = "Erreur backend";
    ui.invalidated.hidden = false;
    return null;
  } finally {
    busy = false;
    updateInteractionLock();
  }
}

function scheduleNextStep() {
  stopTimers();
  if (!state?.started || state.paused || !(state.pending_actions?.length)) return;
  const delay = 1900 / (state.speed || 1);
  stepTimer = setTimeout(async () => {
    const previous = state;
    const result = await fetchAndRender(api.step);
    if (result && previous.response?.replanned !== result.response?.replanned) {
      stopTimers();
      return;
    }
    if (result) scheduleNextStep();
  }, delay);
}

async function submitEvent(kind) {
  stopTimers();
  const previous = state;
  const operation = kind === "patient"
    ? api.randomCriticalPatient
    : kind === "random_patient"
      ? api.randomPatient
      : () => api.trigger(kind);
  const result = await fetchAndRender(operation);
  if (!result) {
    if (state?.pending_actions?.length) scheduleNextStep();
    return;
  }
  if (result.response?.replanned) {
    ui.invalidated.hidden = false;
    ui.bubble.textContent = result.response.message;
  }
  if (result.pending_actions?.length) scheduleNextStep();
  if (previous && result.last_execution?.action_id !== previous.last_execution?.action_id) {
    draw();
  }
}

document.querySelector("#start").addEventListener("click", async () => {
  stopTimers();
  const result = await fetchAndRender(api.start);
  if (result) scheduleNextStep();
});

document.querySelector("#pause").addEventListener("click", async () => {
  paused = true;
  stopTimers();
  await fetchAndRender(api.pause);
  if (animation) {
    animation.pausedAt = performance.now();
    cancelAnimationFrame(animationFrame);
    frameScheduled = false;
    draw();
  }
});

document.querySelector("#resume").addEventListener("click", async () => {
  paused = false;
  if (animation?.pausedAt) {
    animation.startedAt += performance.now() - animation.pausedAt;
    delete animation.pausedAt;
  }
  const result = await fetchAndRender(api.resume);
  if (result) scheduleNextStep();
});

document.querySelector("#reset").addEventListener("click", async () => {
  stopTimers();
  paused = false;
  animation = null;
  selectedEntity = null;
  lastAnimationKey = null;
  const result = await fetchAndRender(api.reset);
  if (result) draw();
});

document.querySelector("#icu-scenario").addEventListener("click", async () => {
  if (scenarioRunning || busy) return;
  scenarioRunning = true;
  updateInteractionLock();
  stopTimers();
  paused = false;
  animation = null;
  selectedEntity = null;
  lastAnimationKey = null;
  try {
    const resetState = await api.reset("critical_arrival");
    render(resetState);
    const started = await api.start();
    render(started);
    const arrival = await api.randomCriticalPatient();
    render(arrival);
    if (arrival.last_execution?.action_id) {
      await new Promise((resolve) => setTimeout(resolve, 1850 / (arrival.speed || 1)));
    }
    const interruption = await api.trigger("icu_unavailable");
    render(interruption);
    ui.invalidated.hidden = false;
    ui.bubble.textContent = interruption.response?.message ?? ui.bubble.textContent;
  } catch (error) {
    ui.bubble.textContent = error.message;
  } finally {
    scenarioRunning = false;
    updateInteractionLock();
  }
});

document.querySelector("#professor-demo").addEventListener("click", async () => {
  if (scenarioRunning || busy) return;
  scenarioRunning = true;
  updateInteractionLock();
  stopTimers();
  paused = false;
  animation = null;
  selectedEntity = null;
  lastAnimationKey = null;
  const wait = (milliseconds) =>
    new Promise((resolve) => setTimeout(resolve, milliseconds));
  try {
    render(await api.reset("professor_demo"));
    render(await api.start());
    while (state?.pending_actions?.length) {
      await wait(650 / (state.speed || 1));
      render(await api.step());
    }

    ui.bubble.textContent = "Événement environnemental : ICU1 devient indisponible. Les affectations existantes sont conservées.";
    render(await api.trigger("icu_unavailable"));
    await wait(900);

    ui.bubble.textContent = "Arrivée de P4 : M6 met à jour la situation puis relance prédiction, raisonnement, allocation M4 et planification M5.";
    const arrival = await api.professorDemoCriticalPatient();
    render(arrival);
    while (state?.pending_actions?.length) {
      await wait(650 / (state.speed || 1));
      render(await api.step());
    }
  } catch (error) {
    ui.bubble.textContent = `La démonstration a échoué : ${error.message}`;
    ui.connectionLabel.textContent = "Erreur backend";
  } finally {
    scenarioRunning = false;
    updateInteractionLock();
  }
});

ui.speed.addEventListener("input", () => {
  ui.speedValue.textContent = `${ui.speed.value}×`;
});
ui.speed.addEventListener("change", async () => {
  const result = await fetchAndRender(() => api.speed(Number(ui.speed.value)));
  if (result) scheduleNextStep();
});

document.querySelectorAll("[data-event]").forEach((button) => {
  button.addEventListener("click", () => submitEvent(button.dataset.event));
});

canvas.addEventListener("pointermove", (event) => {
  const bounds = canvas.getBoundingClientRect();
  const x = ((event.clientX - bounds.left) / bounds.width) * world.width;
  const y = ((event.clientY - bounds.top) / bounds.height) * world.height;
  const target = [...hitTargets].reverse().find(
    (item) => Math.hypot(item.x - x, item.y - y) <= item.radius,
  );
  entityTooltip(target, event.clientX, event.clientY);
});

canvas.addEventListener("pointerleave", () => entityTooltip(null));
canvas.addEventListener("click", (event) => {
  const bounds = canvas.getBoundingClientRect();
  const x = ((event.clientX - bounds.left) / bounds.width) * world.width;
  const y = ((event.clientY - bounds.top) / bounds.height) * world.height;
  const target = [...hitTargets].reverse().find(
    (item) => Math.hypot(item.x - x, item.y - y) <= item.radius,
  );
  selectedEntity = target ? { type: target.type, id: target.id } : null;
  renderEntityDetails();
  draw();
});

document.querySelector("#auto-events").addEventListener("change", (event) => {
  if (autoTimer) clearInterval(autoTimer);
  autoTimer = null;
  if (event.target.checked) {
    autoTimer = setInterval(() => {
      if (!busy && !scenarioRunning && state?.started && !state.paused) submitEvent("patient");
    }, 14000);
  }
});

async function initialize() {
  resizeCanvas();
  try {
    render(await api.state());
  } catch (error) {
    ui.connectionLabel.textContent = "Backend indisponible";
    ui.bubble.textContent = error.message;
    draw();
  }
  pollTimer = setInterval(async () => {
    if (!busy && !scenarioRunning && !animation) {
      try {
        render(await api.state());
      } catch {
        ui.connection.classList.remove("connected");
        ui.connectionLabel.textContent = "Backend indisponible";
      }
    }
  }, 2500);
  window.addEventListener("resize", resizeCanvas);
}

window.addEventListener("pagehide", () => {
  stopTimers();
  if (autoTimer) clearInterval(autoTimer);
  if (pollTimer) clearInterval(pollTimer);
  cancelAnimationFrame(animationFrame);
  frameScheduled = false;
});

initialize();
