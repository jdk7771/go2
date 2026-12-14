(() => {
  const palette = {
    SUPPORT: "#4bdcb8", CEILING: "#ffb969", WALL: "#7eb2ff", UNCERTAIN: "#d497e7",
    STEP: "#d5a6ff", GAP: "#d5a6ff", CONTINUOUS: "#a68de4", OVERHEAD: "#ffc57c",
    grid: "#335066", labels: "#a7bfd1", points: "#d8eaff",
  };
  const math = {
    clamp: (value, lo, hi) => Math.min(hi, Math.max(lo, value)),
    tick: (value) => Number(value.toFixed(2)).toString(),
  };
  const modes = ["orbit", "plan", "profile", "esdf"];

  function prepare(data) {
    const metres = point => point.map(value => value/1000);
    const vertices = data.vertices.map(metres);
    const patches = data.patches.map(patch => {
      const faces = [];
      for (let i = 0; i < patch.faces.length; i += 4) faces.push(patch.faces.slice(i, i+4));
      return {...patch, faces};
    });
    const field = data.field;
    const bytes = field.data ? Int8Array.from(atob(field.data), byte => byte.charCodeAt(0)) : null;
    return {...data, vertices, patches, points: data.points.map(metres), field: {...field, bytes}};
  }

  function sectionSegments(face, y) {
    const tolerance = 1e-8;
    const points = [];
    const onPlane = face.map(p => Math.abs(p[1]-y) < tolerance);
    if (onPlane.every(Boolean)) return face.map((a, i) => [a, face[(i+1)%face.length]]);
    for (let i = 0; i < face.length; i++) {
      const j = (i+1)%face.length;
      const a = face[i], b = face[j];
      if (onPlane[i]) points.push(a);
      if (onPlane[i] || onPlane[j] || (a[1]-y)*(b[1]-y) >= 0) continue;
      const t = (y-a[1])/(b[1]-a[1]);
      points.push([a[0]+t*(b[0]-a[0]), y, a[2]+t*(b[2]-a[2])]);
    }
    if (points.length < 2) return [];
    points.sort((a,b) => a[0]-b[0] || a[2]-b[2]);
    return [[points[0], points[points.length-1]]];
  }

  function contains(polygon, x, y) {
    let inside = false;
    for (let i = 0, k = polygon.length-1; i < polygon.length; k = i++) {
      const [ax, ay] = polygon[i], [bx, by] = polygon[k];
      if ((ay > y) !== (by > y) && x < (bx-ax)*(y-ay)/(by-ay)+ax) inside = !inside;
    }
    return inside;
  }

  function esdfAt(field, slice, x, z) {
    const [nx, , nz] = field.shape, [ox, , oz] = field.origin, h = field.step;
    const column = Math.floor((x-ox)/h+.5), row = Math.floor((z-oz)/h+.5);
    if (!field.bytes || column < 0 || column >= nx || row < 0 || row >= nz) return null;
    return field.bytes[(slice*nz+row)*nx+column];
  }

  function create(canvas, {onSelect, onProbe}) {
    const context = canvas.getContext("2d");
    if (!context) throw new Error("当前浏览器无法绘制地图");

    let data = null, mode = "orbit", slice = 0, selected = null;
    let yaw = -.52, pitch = .47, magnification = 1, drag = null, frame = 0;
    let pickFaces = [], probe = null;
    const layers = {surfaces: true, points: true, links: true};
    const colors = Array.from({length: 46}, (_, cm) => {
      const t = Math.pow(cm/45, .46);
      return `rgb(${Math.round(86-65*t)},${Math.round(209-147*t)},${Math.round(181-108*t)})`;
    });

    function path(points, close = false) {
      context.beginPath();
      context.moveTo(points[0][0], points[0][1]);
      for (let i = 1; i < points.length; i++) context.lineTo(points[i][0], points[i][1]);
      if (close) context.closePath();
    }

    function line(points, color, width = 1, opacity = 1, dash = []) {
      if (points.length < 2) return;
      path(points);
      context.strokeStyle = color;
      context.lineWidth = width;
      context.globalAlpha = opacity;
      context.setLineDash(dash);
      context.stroke();
      context.setLineDash([]);
      context.globalAlpha = 1;
    }

    function label(text, x, y, align = "center", color = palette.labels) {
      context.font = '12px system-ui, "Noto Sans CJK SC", sans-serif';
      context.textAlign = align;
      context.textBaseline = "middle";
      context.fillStyle = color;
      context.fillText(text, x, y);
    }

    function dot(x, y, radius, color) {
      context.beginPath();
      context.arc(x,y,radius,0,Math.PI*2);
      context.fillStyle = color;
      context.fill();
    }

    function visiblePoints(points, project, size, opacity) {
      if (!layers.points) return;
      context.fillStyle = palette.points;
      context.globalAlpha = opacity;
      for (const point of points) {
        const [x,y] = project(point);
        context.fillRect(x-size/2,y-size/2,size,size);
      }
      context.globalAlpha = 1;
    }

    function spatial(width, height) {
      const plan = mode === "plan";
      const psi = plan ? 0 : yaw;
      const theta = plan ? Math.PI/2 : pitch;
      const co = Math.cos(psi), si = Math.sin(psi), cp = Math.cos(theta), sp = Math.sin(theta);
      const [low, high] = data.limits;
      const [floor, top] = data.zLimits;
      const zCenter = (floor+top)/2;
      const project = ([x,y,z]) => {
        const a = x*co-y*si, b = x*si+y*co, c = z-zCenter;
        return [a, b*sp+c*cp, -b*cp+c*sp];
      };
      const corners = [low[0],high[0]].flatMap(x => [low[1],high[1]].flatMap(y =>
        [floor,top].map(z => project([x,y,z]))));
      const ranges = [0,1].map(axis => {
        const values = corners.map(p => p[axis]);
        return [Math.min(...values),Math.max(...values)];
      });
      const scale = magnification*Math.min((width-74)/(ranges[0][1]-ranges[0][0]),
                                            (height-66)/(ranges[1][1]-ranges[1][0]));
      const at = coordinates => {
        const [x,y,depth] = project(coordinates);
        return [width/2 + (x-(ranges[0][0]+ranges[0][1])/2)*scale,
                height/2 - (y-(ranges[1][0]+ranges[1][1])/2)*scale, depth];
      };
      for (let x = low[0]; x <= high[0] + 1e-6; x += .25) {
        const strong = Math.abs(x*2-Math.round(x*2)) < 1e-6;
        line([at([x,low[1],floor]),at([x,high[1],floor])],palette.grid,1,strong ? .95 : .47);
        if (strong && (width > 500 || Math.abs(x % 1) < 1e-6)) {
          const [sx,sy] = at([x,low[1],floor]);
          label(math.tick(x),sx,sy+14);
        }
      }
      for (let y = low[1]; y <= high[1] + 1e-6; y += .25) {
        const strong = Math.abs(y*2-Math.round(y*2)) < 1e-6;
        line([at([low[0],y,floor]),at([high[0],y,floor])],palette.grid,1,strong ? .95 : .47);
        if (plan && strong && (width > 500 || Math.abs(y % 1) < 1e-6)) {
          const [sx,sy] = at([low[0],y,floor]);
          label(math.tick(y),sx-10,sy,"right");
        }
      }
      const [x0,y0] = at([high[0],low[1],floor]);
      const [x1,y1] = at([low[0],high[1],floor]);
      label("X (m)",x0-6,y0+23);
      label("Y (m)",x1-6,y1-13);
      if (!plan) {
        const origin = at([low[0],low[1],floor]);
        const end = at([low[0],low[1],top]);
        line([origin,end],palette.grid,1.2);
        label("Z (m)",end[0]-8,end[1]-11);
      }

      const view = data.vertices.map(at);
      const faces = [];
      if (layers.surfaces) {
        for (const patch of data.patches) {
          for (const face of patch.faces) {
            const polygon = face.map(i => view[i]);
            faces.push({patch, polygon, depth: polygon.reduce((sum,p) => sum+p[2],0)});
          }
        }
        faces.sort((a,b) => a.depth-b.depth);
        for (const {patch,polygon} of faces) {
          path(polygon,true);
          context.fillStyle = palette[patch.role];
          context.globalAlpha = patch.id === selected ? .62 :
            patch.role === "CEILING" ? .44 : patch.role === "WALL" ? .38 : .29;
          context.fill();
        }
        context.globalAlpha = 1;
      }
      pickFaces = faces;
      visiblePoints(data.points, at, plan ? 1.1 : 1.4, .49);
      if (layers.surfaces) {
        for (const patch of data.patches) for (const [hole, ring] of patch.rings) {
          line(ring.map(i => view[i]), palette[patch.role], patch.id === selected ? 2.7 : 1.12,
               patch.id === selected ? 1 : .81, hole ? [4, 4] : []);
        }
      }
      if (layers.links) {
        for (const [relation, a, b] of data.links) {
          if (plan && relation === "OVERHEAD") continue;
          const [p0,p1] = [view[a],view[b]];
          if (Math.hypot(p1[0]-p0[0],p1[1]-p0[1]) < 2.5) {
            dot(p0[0],p0[1],1.6,palette[relation]);
          } else {
            line([p0,p1],palette[relation],1.22,.78,relation === "OVERHEAD" ? [3,4] : []);
          }
        }
      }
    }

    function chart(width, height, bounds, square) {
      const [xmin,xmax,zmin,zmax] = bounds;
      const availX = width-98, availZ = height-90;
      const sx = square ? Math.min(availX/(xmax-xmin),availZ/(zmax-zmin)) : availX/(xmax-xmin);
      const sz = square ? sx : availZ/(zmax-zmin);
      const left = (width-(xmax-xmin)*sx)/2 + 5;
      const bottom = (height+(zmax-zmin)*sz)/2 - 4;
      return {
        at: ([x, , z]) => [left + (x-xmin)*sx,bottom-(z-zmin)*sz],
        from: (px, py) => [xmin+(px-left)/sx,zmin+(bottom-py)/sz],
        sx, sz, left, bottom, xmin,xmax,zmin,zmax,
      };
    }

    function chartAxes(box, width, height, grid) {
      const {at,xmin,xmax,zmin,zmax} = box;
      const [left,bottom] = at([xmin,0,zmin]), [right,top] = at([xmax,0,zmax]);
      const xstep = width < 430 ? 1.0 : .5;
      const zstep = zmax-zmin > 1.45 ? .5 : .25;
      for (let x = Math.ceil(xmin/xstep)*xstep; x <= xmax; x += xstep) {
        const [px] = at([x,0,zmin]);
        if (grid) line([[px,bottom],[px,top]], palette.grid, 1, .55);
        label(math.tick(x),px,bottom+13);
      }
      for (let z = Math.ceil(zmin/zstep)*zstep; z <= zmax; z += zstep) {
        const [,py] = at([xmin,0,z]);
        if (grid) line([[left,py],[right,py]], palette.grid, 1, .55);
        label(math.tick(z),left-10,py,"right");
      }
      line([[left,top],[left,bottom],[right,bottom]],palette.grid,1.2);
      label("X (m)",(left+right)/2,Math.min(height-11,bottom+33));
      label("Z (m)",left,top-15);
    }

    function yAt() {
      return data.field.origin[1]+slice*data.field.step;
    }

    function profile(width, height) {
      const [low, high] = data.limits;
      const y = yAt();
      const box = chart(width,height,[low[0],high[0],...data.zLimits],false);
      chartAxes(box,width,height,true);
      const points = data.points.filter(p => Math.abs(p[1]-y) <= data.field.step*.55);
      visiblePoints(points,box.at,2.0,.6);
      let drawn = false;
      if (layers.surfaces) {
        for (const patch of data.patches) {
          for (const indices of patch.faces) {
            const vertices = indices.map(i => data.vertices[i]);
            for (const span of sectionSegments(vertices,y)) {
              line(span.map(box.at),palette[patch.role],patch.role === "WALL" ? 1.5 : 3,.93);
              drawn = true;
            }
          }
        }
      }
      if (layers.surfaces && !drawn && (!points.length || !layers.points)) {
        label("该 Y 位置没有曲面交线",width/2,height/2,"center","#e7f3ff");
      }
      const headroom = data.center.clearance;
      if (layers.surfaces && headroom !== null && Math.abs(y) < 1e-5) {
        const bottom = data.center.supports[0];
        const [a,b] = [box.at([0,0,bottom]),box.at([0,0,bottom+headroom])];
        line([a,b],"#b9cae5",1.3,.95,[4,3]);
        dot(a[0],a[1],3,palette.SUPPORT);
        dot(b[0],b[1],3,palette.CEILING);
        label(`净空 ${headroom.toFixed(3)} m`,a[0]+9,(a[1]+b[1])/2,"left","#e7f3ff");
      }
    }

    function esdf(width, height) {
      const field = data.field, [ox, , oz] = field.origin, [nx, , nz] = field.shape, h = field.step;
      const box = chart(width,height,[ox-h/2,ox+(nx-.5)*h,oz-h/2,oz+(nz-.5)*h],true);
      const y = yAt();
      const dx = box.sx*h, dz = box.sz*h;
      const base = slice*nz*nx;
      if (field.bytes) {
        for (let row = 0; row < nz; row++) {
          for (let column = 0; column < nx; column++) {
            const cell = field.bytes[base+row*nx+column];
            const [x,z] = box.at([ox+(column-.5)*h,0,oz+(row+.5)*h]);
            context.fillStyle = cell < 0 ? "#f28b80" : colors[cell];
            context.fillRect(x,z,dx+.3,dz+.3);
          }
        }
      }
      chartAxes(box,width,height,false);
      visiblePoints(data.points.filter(p => Math.abs(p[1]-y) <= h*.55),box.at,2.0,.8);
      if (!field.bytes) label("本帧没有障碍占据体素",width/2,height/2,"center","#e7f3ff");
      probe = box.from;
    }

    function draw() {
      frame = 0;
      const {width,height} = canvas.getBoundingClientRect();
      if (!width || !height) return;
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.round(width*ratio), h = Math.round(height*ratio);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      context.setTransform(ratio,0,0,ratio,0,0);
      context.clearRect(0,0,width,height);
      pickFaces = [];
      probe = null;
      if (!data) return;
      if (mode === "orbit" || mode === "plan") spatial(width,height);
      else if (mode === "profile") profile(width,height);
      else esdf(width,height);
    }

    function redraw() {
      if (!frame) frame = requestAnimationFrame(draw);
    }

    function reset() {
      yaw = -.52;
      pitch = .47;
      magnification = 1;
      redraw();
    }

    function zoom(factor) {
      magnification = math.clamp(magnification*factor,.63,3.15);
      redraw();
    }

    canvas.addEventListener("pointerdown", event => {
      if ((mode !== "orbit" && mode !== "plan") || event.button !== 0) return;
      drag = {id:event.pointerId, x:event.clientX, y:event.clientY, travel:0};
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      const rect = canvas.getBoundingClientRect();
      if (mode === "esdf" && probe && data) {
        const [x,z] = probe(event.clientX-rect.left,event.clientY-rect.top);
        const sample = esdfAt(data.field,slice,x,z);
        onProbe(sample === null ? null : {x,z, sample, clipCm:data.field.clipCm});
      }
      if (!drag || drag.id !== event.pointerId) return;
      const dx = event.clientX-drag.x, dy = event.clientY-drag.y;
      drag.x = event.clientX;
      drag.y = event.clientY;
      drag.travel += Math.hypot(dx,dy);
      if (mode === "orbit" && drag.travel > 3) {
        yaw += dx*.009;
        pitch = math.clamp(pitch + dy*.008,-.45,1.4);
        canvas.classList.add("is-dragging");
        redraw();
      }
    });
    canvas.addEventListener("pointerup", event => {
      if (!drag || drag.id !== event.pointerId) return;
      if (drag.travel <= 3) {
        const {left,top} = canvas.getBoundingClientRect();
        const x = event.clientX-left, y = event.clientY-top;
        const face = [...pickFaces].reverse().find(item => contains(item.polygon,x,y));
        selected = face?.patch.id ?? null;
        onSelect(face?.patch ?? null);
        redraw();
      }
    });
    canvas.addEventListener("lostpointercapture", () => {
      drag = null;
      canvas.classList.remove("is-dragging");
    });
    canvas.addEventListener("pointerleave", () => onProbe(null));
    canvas.addEventListener("wheel", event => {
      if (mode !== "orbit" && mode !== "plan") return;
      event.preventDefault();
      zoom(Math.exp(-math.clamp(event.deltaY,-180,180)*.002));
    }, {passive:false});
    canvas.addEventListener("keydown", event => {
      if (mode !== "orbit" && mode !== "plan") return;
      if (event.key === "+" || event.key === "=") zoom(1.18);
      else if (event.key === "-") zoom(1/1.18);
      else if (mode === "orbit" && ["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(event.key)) {
        if (event.key === "ArrowLeft") yaw -= .12;
        if (event.key === "ArrowRight") yaw += .12;
        if (event.key === "ArrowUp") pitch = math.clamp(pitch + .10,-.45,1.4);
        if (event.key === "ArrowDown") pitch = math.clamp(pitch - .10,-.45,1.4);
        redraw();
      } else return;
      event.preventDefault();
    });
    new ResizeObserver(redraw).observe(canvas);

    return {
      setScene(next) {
        data = prepare(next);
        const field = data.field;
        slice = math.clamp(Math.round(-field.origin[1]/field.step),0,field.shape[1]-1);
        selected = null;
        reset();
        return {slice,y:yAt()};
      },
      setMode(next) {
        if (!modes.includes(next)) return;
        mode = next;
        canvas.dataset.mode = next;
        redraw();
      },
      setSlice(index) {
        slice = math.clamp(index,0,data.field.shape[1]-1);
        redraw();
        return yAt();
      },
      show(layer, value) {
        layers[layer] = value;
        if (layer === "surfaces" && !value) {
          selected = null;
          onSelect(null);
        }
        redraw();
      },
      zoom, reset,
    };
  }

  window.QuadricViewer = {create, prepare, sectionSegments, contains, esdfAt};
})();
