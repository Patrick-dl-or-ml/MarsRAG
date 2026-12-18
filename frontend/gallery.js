// The public build uses CSS scenery instead of redistributed agency photographs.
const albums = new Map([
  ["地火通信与轨道中继", ["从火星到地球", "追踪一张照片如何经轨道器传回地面。"]],
  ["火星车任务与故障案例", ["探索火星地表", "查阅车辆任务记录和故障案例。"]],
  ["火星车科学仪器与观测", ["看见岩石之下", "了解相机、光谱仪和雷达各自能测到什么。"]],
]);

export function albumFor(name) {
  const [title, subtitle] = albums.get(name) || ["从火星档案找答案", "选库提问，点开引用核对原文。"];
  return {title, subtitle};
}

export function missionPhoto(name, place) {
  const figure = document.createElement("div");
  if (place === "library") {
    figure.className = "mission-photo";
    figure.textContent = albumFor(name).title;
  } else {
    figure.className = "photo-scene";
    const sky = document.createElement("div");
    sky.className = "scene-background";
    const link = document.createElement("a");
    link.href = "/";
    link.textContent = "三语检索实验 ↗";
    figure.append(sky, link);
  }
  return figure;
}
