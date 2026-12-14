"""Streamlit UI for the optional Duolingo-style Quantum AI learning journey."""

import streamlit as st
import random
import streamlit.components.v1 as components
from modules.learning_content import LESSONS, PASS_MARK



def _render_interactive_bloch_sphere():
    """Render a lightweight canvas Bloch sphere whose state vector follows the pointer."""
    html = r"""
    <!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
    <style>
      *{box-sizing:border-box} body{margin:0;background:transparent;font-family:Inter,ui-sans-serif,system-ui,sans-serif;color:#e8eaf7}
      .stage{height:390px;position:relative;overflow:hidden;border:1px solid rgba(151,145,220,.25);border-radius:22px;background:radial-gradient(circle at 50% 42%,rgba(87,75,160,.24),transparent 48%),linear-gradient(145deg,rgba(24,28,57,.92),rgba(10,22,39,.94));}
      canvas{width:100%;height:100%;display:block;cursor:crosshair}
      .hint{position:absolute;left:18px;bottom:15px;font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:#a9b4d2;pointer-events:none}
      .readout{position:absolute;right:16px;top:14px;text-align:right;font-size:11px;color:#c8c9e6;line-height:1.7;pointer-events:none}
      .readout b{color:#9ee8ed;font-weight:650}
    </style></head><body>
    <div class="stage"><canvas id="bloch"></canvas><div class="readout">QUBIT STATE<br><b id="state">|0⟩</b><br><span id="coords">θ 0.00 · φ 0.00</span></div><div class="hint">Move left/right for full rotation · move up/down from north to south</div></div>
    <script>
    (()=>{
      const canvas=document.getElementById('bloch'),ctx=canvas.getContext('2d');
      const state=document.getElementById('state'),coords=document.getElementById('coords');
      let w=0,h=0,dpr=1,rx=-.28,ry=.55,targetX=0,targetY=0,theta=0,phi=0,active=false,last=0;
      const resize=()=>{const r=canvas.getBoundingClientRect();dpr=Math.min(devicePixelRatio||1,2);w=r.width;h=r.height;canvas.width=w*dpr;canvas.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0)};
      new ResizeObserver(resize).observe(canvas);resize();
      const project=(v)=>{let [x,y,z]=v;let cy=Math.cos(ry),sy=Math.sin(ry),cx=Math.cos(rx),sx=Math.sin(rx);let x1=x*cy+z*sy,z1=-x*sy+z*cy;let y1=y*cx-z1*sx,z2=y*sx+z1*cx;let scale=Math.min(w,h)*.34;return [w*.5+x1*scale,h*.49-y1*scale,z2]};
      const line=(a,b,color,width=1)=>{let p=project(a),q=project(b);ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()};
      const draw=()=>{ctx.clearRect(0,0,w,h);let c=[0,0,0],R=1;
        // soft halo and sphere outline
        let center=project(c),edge=project([1,0,0]),rad=Math.hypot(edge[0]-center[0],edge[1]-center[1]);
        let glow=ctx.createRadialGradient(center[0],center[1],rad*.1,center[0],center[1],rad*1.35);glow.addColorStop(0,'rgba(79,105,190,.10)');glow.addColorStop(1,'rgba(67,180,204,0)');ctx.fillStyle=glow;ctx.beginPath();ctx.arc(center[0],center[1],rad*1.35,0,Math.PI*2);ctx.fill();
        // latitude and longitude great circles
        for(let j=-2;j<=2;j++){let lat=j*Math.PI/10;ctx.beginPath();for(let i=0;i<=100;i++){let a=i/100*Math.PI*2,p=project([Math.cos(lat)*Math.cos(a),Math.sin(lat),Math.cos(lat)*Math.sin(a)]);i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]);}ctx.strokeStyle=j===0?'rgba(174,190,231,.48)':'rgba(142,157,207,.22)';ctx.lineWidth=j===0?1.1:.8;ctx.stroke();}
        for(let j=0;j<6;j++){let a=j*Math.PI/6;ctx.beginPath();for(let i=0;i<=100;i++){let t=i/100*Math.PI*2,p=project([Math.cos(t)*Math.cos(a),Math.sin(t),Math.cos(t)*Math.sin(a)]);i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]);}ctx.strokeStyle='rgba(142,157,207,.23)';ctx.lineWidth=.8;ctx.stroke();}
        // coordinate axes
        line([-1.18,0,0],[1.18,0,0],'rgba(232,180,130,.8)',1.3);line([0,-1.18,0],[0,1.18,0],'rgba(135,224,198,.8)',1.3);line([0,0,-1.18],[0,0,1.18],'rgba(137,177,255,.8)',1.3);
        const labels=[[[1.28,0,0],'X'],[[0,1.28,0],'Z'],[[0,0,1.28],'Y']];ctx.font='11px system-ui';labels.forEach(([v,t])=>{let p=project(v);ctx.fillStyle='#b8c5e5';ctx.fillText(t,p[0]+4,p[1]-4)});
        // state vector on Bloch sphere
        let v=[Math.sin(theta)*Math.cos(phi),Math.cos(theta),Math.sin(theta)*Math.sin(phi)],tip=project(v),base=project([0,0,0]);
        ctx.beginPath();ctx.moveTo(base[0],base[1]);ctx.lineTo(tip[0],tip[1]);ctx.strokeStyle='#80e7ed';ctx.lineWidth=3;ctx.shadowColor='#59d9e8';ctx.shadowBlur=13;ctx.stroke();ctx.shadowBlur=0;
        ctx.beginPath();ctx.arc(tip[0],tip[1],5.5,0,Math.PI*2);ctx.fillStyle='#eaffff';ctx.fill();ctx.strokeStyle='#55d7e5';ctx.lineWidth=2;ctx.stroke();
        state.textContent=theta<.18?'|0⟩':(theta>Math.PI-.18?'|1⟩':'α|0⟩ + β|1⟩');coords.textContent='θ '+theta.toFixed(2)+' · φ '+phi.toFixed(2);
      };
      const pointer=e=>{
        const r=canvas.getBoundingClientRect();
        // Map the entire rectangular interaction area to the full Bloch sphere:
        // left/right = azimuth 0..2π; top/bottom = polar angle 0..π.
        const nx=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width));
        const ny=Math.max(0,Math.min(1,(e.clientY-r.top)/r.height));
        phi=nx*Math.PI*2;
        theta=ny*Math.PI;
        active=true;
      };
      canvas.addEventListener('pointermove',pointer);canvas.addEventListener('pointerleave',()=>{active=false});
      const frame=t=>{let dt=Math.min((t-last)/1000,.04);last=t;if(!active){ry+=dt*.12;theta+=(Math.PI*.18-theta)*.012;}else{rx+=(targetX-rx)*.06;ry+=(targetY-ry)*.06;}draw();requestAnimationFrame(frame)};requestAnimationFrame(frame);
    })();
    </script></body></html>
    """
    components.html(html, height=405, scrolling=False)

def _init_learning_state():
    defaults = {
        "learning_choice_made": False,
        "learning_mode": None,
        "learning_current_lesson": 0,
        "learning_completed_lessons": [],
        "learning_unlocked_lessons": [0],
        "learning_main_lab_access": False,
        "learning_quiz_results": {},
        "learning_quiz_submitted": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _set_main_lab_access():
    st.session_state.learning_main_lab_access = True
    st.rerun()


def _return_to_main_lab():
    st.session_state.learning_main_lab_access = True
    if "main_page_navigation" in st.session_state:
        st.session_state.main_page_navigation = "Dashboard"
    st.rerun()


def _header():
    st.markdown(
        """
        <div class="quest-hero">
          <div class="quest-kicker">YOUR INTERACTIVE LEARNING ADVENTURE</div>
          <h1>Quantum Quest</h1>
          <p>A guided introduction to quantum computing and quantum machine learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _progress():
    completed = len(st.session_state.learning_completed_lessons)
    total = len(LESSONS)
    pct = int((completed / total) * 100)
    st.markdown(
        f"""
        <div class="quest-progress-wrap">
          <div class="quest-progress-label"><span>YOUR LEARNING JOURNEY</span><b>{completed}/{total} levels complete</b></div>
          <div class="quest-progress-track"><div class="quest-progress-fill" style="width:{pct}%"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _lesson_map():
    _header()
    _progress()
    st.markdown("## Your learning path")
    st.caption("Pass each five-question quiz to unlock the next topic. You can enter the lab whenever you want.")

    completed = set(st.session_state.learning_completed_lessons)
    unlocked = set(st.session_state.learning_unlocked_lessons)

    for idx, lesson in enumerate(LESSONS):
        is_done = idx in completed
        is_open = idx in unlocked
        status = "COMPLETED ✓" if is_done else ("READY TO LEARN" if is_open else "LOCKED 🔒")
        card_color = lesson["color"]
        with st.container(border=True):
            col_icon, col_text, col_action = st.columns([0.8, 4.2, 1.5], vertical_alignment="center")
            with col_icon:
                st.markdown(
                    f'<div class="quest-level-icon" style="background:{card_color}22;border:1px solid {card_color}88">{idx + 1:02d}</div>',
                    unsafe_allow_html=True,
                )
            with col_text:
                st.markdown(f"**Level {idx + 1}: {lesson['title']}**")
                st.caption(f"{lesson['subtitle']} · {lesson['duration']} · {status}")
            with col_action:
                if is_open:
                    label = "Review" if is_done else ("Continue" if idx == st.session_state.learning_current_lesson else "Start")
                    if st.button(label, key=f"learning_open_{lesson['id']}", width="stretch"):
                        st.session_state.learning_current_lesson = idx
                        st.session_state.learning_view = "lesson"
                        st.session_state.learning_quiz_submitted.pop(lesson["id"], None)
                        for q_index in range(len(lesson["questions"])):
                            st.session_state.pop(f"learning_answer_{lesson['id']}_{q_index}", None)
                        st.rerun()
                else:
                    st.button("Locked", key=f"learning_locked_{lesson['id']}", disabled=True, width="stretch")

    if len(completed) == len(LESSONS):
        st.success("You completed all eight learning levels.")
        if st.button("Enter the Quantum AI Lab", type="primary", width="stretch", key="learning_finish_enter_lab"):
            _return_to_main_lab()


def _get_shuffled_questions(lesson):
    """Return a stable randomized option order for this quiz attempt."""
    cache_key = f"learning_shuffled_questions_{lesson['id']}"
    if cache_key not in st.session_state:
        shuffled = []
        for question in lesson["questions"]:
            item = dict(question)
            options = list(question["options"])
            correct_option = options[question["answer"]]
            random.shuffle(options)
            item["options"] = options
            item["answer"] = options.index(correct_option)
            shuffled.append(item)
        st.session_state[cache_key] = shuffled
    return st.session_state[cache_key]


def _render_lesson(index):
    lesson = LESSONS[index]
    questions = _get_shuffled_questions(lesson)
    _header()
    _progress()

    if st.button("← Back to learning path", key="learning_back_to_map"):
        st.session_state.learning_view = "map"
        st.rerun()

    st.markdown(
        f"""
        <div class="quest-lesson-hero" style="--lesson-accent:{lesson['color']}">
          <div class="quest-kicker">LEVEL {index + 1} OF {len(LESSONS)} · {lesson['duration'].upper()}</div>
          <h1>{lesson['title']}</h1>
          <p>{lesson['subtitle']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### First, the simple explanation")
    st.info(lesson["analogy"])
    st.markdown("### The scientific explanation")
    st.write(lesson["explanation"])

    st.markdown("### Key points")
    for item in lesson["takeaways"]:
        st.markdown(f"- {item}")

    with st.container(border=True):
        st.markdown(f"### {lesson['activity_title']}")
        st.write(lesson["activity"])

    st.divider()
    st.markdown("## Knowledge check")
    st.caption(f"Answer all five questions. You need {PASS_MARK}/5 to unlock the next level. You can retry if needed.")

    quiz_key = lesson["id"]
    submitted = st.session_state.learning_quiz_submitted.get(quiz_key, False)
    previous_score = st.session_state.learning_quiz_results.get(quiz_key)

    if submitted and previous_score is not None:
        score = previous_score
        st.markdown(f"### Your score: {score}/5")
        if score >= PASS_MARK:
            st.success("You passed this level. The next topic is now unlocked.")
            if index + 1 < len(LESSONS):
                if st.button("Continue to the next level →", type="primary", width="stretch", key=f"learning_next_{quiz_key}"):
                    next_idx = index + 1
                    if next_idx not in st.session_state.learning_unlocked_lessons:
                        st.session_state.learning_unlocked_lessons.append(next_idx)
                    if index not in st.session_state.learning_completed_lessons:
                        st.session_state.learning_completed_lessons.append(index)
                    st.session_state.learning_current_lesson = next_idx
                    st.session_state.learning_view = "lesson"
                    st.session_state.learning_quiz_submitted.pop(quiz_key, None)
                    for q_index in range(len(questions)):
                        st.session_state.pop(f"learning_answer_{quiz_key}_{q_index}", None)
                    st.rerun()
            else:
                if index not in st.session_state.learning_completed_lessons:
                    st.session_state.learning_completed_lessons.append(index)
                st.success("You have completed the entire learning path.")
                if st.button("Enter the Quantum AI Lab", type="primary", width="stretch", key="learning_final_enter_lab"):
                    _return_to_main_lab()
        else:
            st.warning(f"You need {PASS_MARK}/5 to pass. Review the explanations and try again.")
            if st.button("Try the quiz again", type="primary", width="stretch", key=f"learning_retry_{quiz_key}"):
                st.session_state.pop(f"learning_shuffled_questions_{quiz_key}", None)
                st.session_state.learning_quiz_submitted.pop(quiz_key, None)
                for q_index in range(len(questions)):
                    st.session_state.pop(f"learning_answer_{quiz_key}_{q_index}", None)
                st.rerun()

        with st.expander("Review the answers and explanations"):
            for q_index, question in enumerate(questions, start=1):
                st.markdown(f"**{q_index}. {question['q']}**")
                st.caption(f"Correct answer: {question['options'][question['answer']]}")
                st.write(question["why"])
    else:
        with st.form(key=f"learning_quiz_form_{quiz_key}"):
            answers = []
            for q_index, question in enumerate(questions):
                st.markdown(f"**{q_index + 1}. {question['q']}**")
                choice = st.radio(
                    "Choose one answer:",
                    options=list(range(len(question["options"]))),
                    format_func=lambda value, opts=question["options"]: opts[value],
                    index=None,
                    key=f"learning_answer_{quiz_key}_{q_index}",
                    label_visibility="collapsed",
                )
                answers.append(choice)
                if q_index < len(questions) - 1:
                    st.markdown("---")
            submitted_form = st.form_submit_button("Submit level quiz", type="primary", width="stretch")

        if submitted_form:
            if any(answer is None for answer in answers):
                st.warning("Please answer all five questions before submitting.")
            else:
                score = sum(
                    1 for answer, question in zip(answers, questions)
                    if answer == question["answer"]
                )
                st.session_state.learning_quiz_results[quiz_key] = score
                st.session_state.learning_quiz_submitted[quiz_key] = True
                st.rerun()



def render_learning_portal(force=False):
    """Render onboarding/learning UI. Return True when the normal lab should stop rendering."""
    _init_learning_state()

    if st.session_state.learning_main_lab_access and not force:
        return False

    st.markdown(
        """
        <style>
        .quest-hero{padding:30px 30px 26px;border-radius:24px;background:radial-gradient(circle at 85% 15%,#315D83 0%,transparent 32%),linear-gradient(120deg,#30215F,#173C59);border:1px solid #7061B5;margin:8px 0 22px;box-shadow:0 15px 45px #080B1D66}
        .quest-hero h1{font-size:clamp(34px,5vw,52px);margin:8px 0;color:#fff!important;letter-spacing:-1.5px}
        .quest-hero h1 span{color:#BFAEFF}.quest-hero p{font-size:17px;color:#E4E2FA;margin:0}
        .quest-kicker{font-size:11px;letter-spacing:2px;font-weight:800;color:#C6B9FF}
        .quest-progress-wrap{padding:15px 18px;border:1px solid #48436E;background:#1B1D38;border-radius:16px;margin:12px 0 22px}
        .quest-progress-label{display:flex;justify-content:space-between;gap:12px;font-size:11px;letter-spacing:1px;color:#C7C5E9;margin-bottom:9px}
        .quest-progress-label b{letter-spacing:0;color:#EAE7FF}.quest-progress-track{height:10px;background:#34334F;border-radius:99px;overflow:hidden}
        .quest-progress-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#8C6BFF,#37C6D8);transition:width .3s}
        .quest-level-icon{height:54px;width:54px;border-radius:17px;display:flex;align-items:center;justify-content:center;font-size:16px;font-weight:700;letter-spacing:1px;color:#E9E7FF}
        .quest-lesson-hero{padding:24px;border-radius:22px;background:linear-gradient(120deg,#242044,#183C50);border:1px solid var(--lesson-accent);margin:14px 0 22px}
        .quest-lesson-hero h1{font-size:34px;color:#fff!important;margin:4px 0}.quest-lesson-hero p{color:#D9D9EF;margin:0}
        </style>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.learning_choice_made:
        st.markdown(
            """
            <style>
            .welcome-shell{position:relative;overflow:hidden;padding:34px 36px 30px;border-radius:28px;border:1px solid rgba(150,143,220,.30);background:radial-gradient(ellipse at 82% 18%,rgba(69,154,181,.22),transparent 34%),radial-gradient(ellipse at 8% 100%,rgba(119,83,190,.20),transparent 38%),linear-gradient(125deg,#17172f 0%,#182943 58%,#102b3c 100%);box-shadow:0 24px 70px rgba(3,8,22,.38);}
            .welcome-eyebrow{font-size:11px;letter-spacing:.22em;text-transform:uppercase;color:#9ddce1;font-weight:750;margin-bottom:18px}
            .welcome-title{font-size:clamp(38px,5vw,62px);line-height:1.02;letter-spacing:-.055em;color:#f5f4ff;margin:0 0 16px;font-weight:780}
            .welcome-title span{background:linear-gradient(90deg,#b7a6ff,#79dce5);-webkit-background-clip:text;background-clip:text;color:transparent}
            .welcome-copy{font-size:16px;line-height:1.7;color:#c6cce0;max-width:590px;margin:0 0 24px}
            .welcome-meta{display:flex;gap:9px;flex-wrap:wrap;margin-top:24px}
            .welcome-chip{font-size:11px;color:#d9def0;border:1px solid rgba(175,184,222,.24);background:rgba(255,255,255,.045);padding:7px 11px;border-radius:99px;letter-spacing:.04em}
            .path-card{height:100%;padding:22px 22px 18px;border:1px solid rgba(150,143,220,.25);border-radius:20px;background:linear-gradient(145deg,rgba(34,38,70,.88),rgba(17,35,52,.92))}
            .path-card h3{font-size:20px;margin:0 0 8px;color:#f1f0ff}
            .path-card p{font-size:13px;line-height:1.6;color:#bfc6dc;min-height:60px}
            .path-index{font-size:10px;letter-spacing:.17em;color:#8edbe2;font-weight:750;margin-bottom:13px}
            .welcome-note{font-size:12px;color:#9da9c5;text-align:center;margin:14px 0 6px}
            </style>
            <div class="welcome-shell">
              <div class="welcome-eyebrow">Quantum computing · Machine learning · Interactive lab</div>
              <h1 class="welcome-title">Explore the<br><span>quantum world.</span></h1>
              <p class="welcome-copy">A hands-on space to understand quantum computing, experiment with quantum circuits and explore how quantum ideas can be used in machine learning.</p>
              <div class="welcome-meta"><span class="welcome-chip">Interactive simulations</span><span class="welcome-chip">Guided learning</span><span class="welcome-chip">Quantum AI experiments</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        left, right = st.columns([1.05, 0.95], gap="large", vertical_alignment="center")
        with left:
            st.markdown("### Choose your starting point")
            st.markdown("You can change direction at any time. The full lab is always accessible.")
            beginner_col, advanced_col = st.columns(2, gap="medium")
            with beginner_col:
                st.markdown('<div class="path-card"><div class="path-index">PATH 01</div><h3>Start with the basics</h3><p>Build your understanding step by step, with short lessons and knowledge checks.</p></div>', unsafe_allow_html=True)
                if st.button("Begin learning", type="primary", width="stretch", key="learning_choose_beginner"):
                    st.session_state.learning_choice_made = True
                    st.session_state.learning_mode = "beginner"
                    st.session_state.learning_view = "map"
                    st.rerun()
            with advanced_col:
                st.markdown('<div class="path-card"><div class="path-index">PATH 02</div><h3>Go straight to the lab</h3><p>If you know the fundamentals, move directly to datasets, circuits and classifiers.</p></div>', unsafe_allow_html=True)
                if st.button("Explore the lab", width="stretch", key="learning_choose_advanced"):
                    st.session_state.learning_choice_made = True
                    st.session_state.learning_mode = "advanced"
                    _return_to_main_lab()
            st.markdown('<div class="welcome-note">No account or prior experience required. Learning is optional.</div>', unsafe_allow_html=True)
            if st.button("Skip introduction and enter the main lab", key="learning_skip_welcome", width="stretch"):
                st.session_state.learning_choice_made = True
                st.session_state.learning_mode = "skipped"
                _return_to_main_lab()
        with right:
            st.markdown("<div style='font-size:11px;letter-spacing:.18em;color:#aeb9d5;font-weight:700;margin:0 0 8px 4px'>LIVE QUBIT VISUALIZATION</div>", unsafe_allow_html=True)
            _render_interactive_bloch_sphere()
            st.caption("Move your pointer over the sphere to explore how a qubit state changes on the Bloch representation.")
        return True

    view = st.session_state.get("learning_view", "map")
    if view == "lesson":
        _render_lesson(st.session_state.learning_current_lesson)
    else:
        _lesson_map()
        st.markdown("### Ready to begin?")
        if st.button("Start Level 1 →", type="primary", width="stretch", key="learning_start_level_one"):
            st.session_state.learning_current_lesson = 0
            st.session_state.learning_view = "lesson"
            st.rerun()

    if force:
        if st.button("← Return to the main lab", key="learning_return_to_lab", width="stretch"):
            _return_to_main_lab()
    else:
        if st.button("Skip learning and enter the main lab →", key="learning_skip_global", width="stretch"):
            _return_to_main_lab()
    return True
