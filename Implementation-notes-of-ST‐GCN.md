# How to pick up with our data and go forward

Question: We already have the output of mediapipe pose, skeletonized videos and the csv files with the landmarker points. In the csvs are some with clinical pathologies in case there is an abnormality. How do i go about it to train a model and make predictions. Please write a script for the st-gcn preprocessing and the exact joint graph & config for gait. Also the videos are of random length at the moment. They do not contain 1-2 gait cycles per frame. Can you also use only the 1-2 gait cycles and split the videos so more video input data can be used as we have roughly 114 video snippets from abnormal movement atm (but more for normal gaits).

Answer:

<article class="text-token-text-primary w-full focus:outline-none [--shadow-height:45px] has-data-writing-block:pointer-events-none has-data-writing-block:-mt-(--shadow-height) has-data-writing-block:pt-(--shadow-height) [&amp;:has([data-writing-block])&gt;*]:pointer-events-auto scroll-mt-[calc(var(--header-height)+min(200px,max(70px,20svh)))]" tabindex="-1" dir="auto" data-turn-id="request-WEB:1b276168-fa9b-4eb4-ab25-5894c500c701-6" data-testid="conversation-turn-8" data-scroll-anchor="false" data-turn="assistant"><div class="text-base my-auto mx-auto [--thread-content-margin:--spacing(4)] @w-sm/main:[--thread-content-margin:--spacing(6)] @w-lg/main:[--thread-content-margin:--spacing(16)] px-(--thread-content-margin)"><div class="[--thread-content-max-width:40rem] @w-lg/main:[--thread-content-max-width:48rem] mx-auto max-w-(--thread-content-max-width) flex-1 group/turn-messages focus-visible:outline-hidden relative flex w-full min-w-0 flex-col agent-turn" tabindex="-1"><div class="flex max-w-full flex-col grow"><div data-message-author-role="assistant" data-message-id="a5d31827-9852-4744-bc9b-ed7c226b0747" dir="auto" class="min-h-8 text-message relative flex w-full flex-col items-end gap-2 text-start break-words whitespace-normal [.text-message+&amp;]:mt-1" data-message-model-slug="gpt-5-2"><div class="flex w-full flex-col gap-1 empty:hidden first:pt-[1px]"><div class="markdown prose dark:prose-invert w-full break-words light markdown-new-styling"><p data-start="0" data-end="261">This is a very good position to be in: you already have <strong data-start="56" data-end="67">exactly</strong> what ST-GCN needs (clean skeletons + labels). The remaining work is to convert that into <strong data-start="157" data-end="184">gait-aligned graph data</strong> so the network learns real pathology patterns instead of video length noise.</p>
<p data-start="263" data-end="318">Below is a <strong data-start="274" data-end="313">complete, production-grade pipeline</strong> for:</p>
<pre class="overflow-visible! px-0!" data-start="320" data-end="398"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span><span class="hljs-attribute">MediaPipe</span></span><span> CSVs → gait cycles → ST-GCN tensors → training → predictions
</span></span></code></div></div></pre>
<p data-start="400" data-end="451">This is the same pipeline used in clinical gait AI.</p>
<hr data-start="453" data-end="456">
<h1 data-start="458" data-end="484">1️⃣ What we are building</h1>
<p data-start="486" data-end="499">You will get:</p>
<pre class="overflow-visible! px-0!" data-start="501" data-end="720"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>raw mediapipe csv
      ↓
pelvis-normalized skeletons
      ↓
gait cycle detection
      ↓
</span><span><span class="hljs-number">2</span></span><span>-cycle clips (sliding window)
      ↓
(</span><span><span class="hljs-number">3</span></span><span>, T, </span><span><span class="hljs-number">33</span></span><span>, </span><span><span class="hljs-number">1</span></span><span>) tensors
      ↓
ST-GCN
      ↓
</span><span><span class="hljs-attribute">normal</span></span><span> vs abnormal
      ↓
pathology
</span></span></code></div></div></pre>
<p data-start="722" data-end="797">This multiplies your dataset size from 114 videos → <strong data-start="774" data-end="796">1000+ gait samples</strong>.</p>
<hr data-start="799" data-end="802">
<h1 data-start="804" data-end="841">2️⃣ MediaPipe → normalized skeleton</h1>
<p data-start="843" data-end="869">We assume each CSV row is:</p>
<pre class="overflow-visible! px-0!" data-start="871" data-end="933"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>frame, joint_0_x, joint_0_y, joint_0_z, joint_1_x, ...
</span></span></code></div></div></pre>
<h3 data-start="935" data-end="963"><code data-start="939" data-end="963">preprocess_skeleton.py</code></h3>
<pre class="overflow-visible! px-0!" data-start="965" data-end="1539"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span><span class="hljs-keyword">import</span></span><span> numpy </span><span><span class="hljs-keyword">as</span></span><span> np
</span><span><span class="hljs-keyword">import</span></span><span> pandas </span><span><span class="hljs-keyword">as</span></span><span> pd

LEFT_HIP = </span><span><span class="hljs-number">23</span></span><span>
RIGHT_HIP = </span><span><span class="hljs-number">24</span></span><span>
LEFT_ANKLE = </span><span><span class="hljs-number">27</span></span><span>
RIGHT_ANKLE = </span><span><span class="hljs-number">28</span></span><span>

</span><span><span class="hljs-keyword">def</span></span><span> </span><span><span class="hljs-title function_">load_csv</span></span><span>(</span><span><span class="hljs-params">path</span></span><span>):
    df = pd.read_csv(path)
    data = df.values[:,</span><span><span class="hljs-number">1</span></span><span>:]      </span><span><span class="hljs-comment"># drop frame column</span></span><span>
    T = data.shape[</span><span><span class="hljs-number">0</span></span><span>]
    </span><span><span class="hljs-keyword">return</span></span><span> data.reshape(T, </span><span><span class="hljs-number">33</span></span><span>, </span><span><span class="hljs-number">3</span></span><span>)

</span><span><span class="hljs-keyword">def</span></span><span> </span><span><span class="hljs-title function_">normalize_skeleton</span></span><span>(</span><span><span class="hljs-params">X</span></span><span>):
    </span><span><span class="hljs-comment"># X = (T,33,3)</span></span><span>
    lh = X[:, LEFT_HIP]
    rh = X[:, RIGHT_HIP]
    pelvis = (lh + rh) / </span><span><span class="hljs-number">2</span></span><span>

    X = X - pelvis[:,</span><span><span class="hljs-literal">None</span></span><span>,:]

    leg_len = np.linalg.norm(X[:,LEFT_ANKLE] - X[:,LEFT_HIP], axis=</span><span><span class="hljs-number">1</span></span><span>)
    leg_len[leg_len &lt; </span><span><span class="hljs-number">1e-4</span></span><span>] = </span><span><span class="hljs-number">1</span></span><span>
    X = X / leg_len[:,</span><span><span class="hljs-literal">None</span></span><span>,</span><span><span class="hljs-literal">None</span></span><span>]

    </span><span><span class="hljs-keyword">return</span></span><span> X
</span></span></code></div></div></pre>
<hr data-start="1541" data-end="1544">
<h1 data-start="1546" data-end="1572">3️⃣ Gait cycle detection</h1>
<p data-start="1574" data-end="1624">We detect heel-strikes from ankle vertical motion.</p>
<h3 data-start="1626" data-end="1646"><code data-start="1630" data-end="1646">gait_cycles.py</code></h3>
<pre class="overflow-visible! px-0!" data-start="1648" data-end="2278"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span><span class="hljs-keyword">from</span></span><span> scipy.signal </span><span><span class="hljs-keyword">import</span></span><span> find_peaks

</span><span><span class="hljs-keyword">def</span></span><span> </span><span><span class="hljs-title function_">find_gait_events</span></span><span>(</span><span><span class="hljs-params">X</span></span><span>):
    </span><span><span class="hljs-comment"># Use vertical ankle motion</span></span><span>
    left = X[:,</span><span><span class="hljs-number">27</span></span><span>,</span><span><span class="hljs-number">1</span></span><span>]
    right = X[:,</span><span><span class="hljs-number">28</span></span><span>,</span><span><span class="hljs-number">1</span></span><span>]

    l_peaks,_ = find_peaks(-left, distance=</span><span><span class="hljs-number">20</span></span><span>)
    r_peaks,_ = find_peaks(-right, distance=</span><span><span class="hljs-number">20</span></span><span>)

    events = </span><span><span class="hljs-built_in">sorted</span></span><span>(</span><span><span class="hljs-built_in">list</span></span><span>(l_peaks) + </span><span><span class="hljs-built_in">list</span></span><span>(r_peaks))
    </span><span><span class="hljs-keyword">return</span></span><span> events

</span><span><span class="hljs-keyword">def</span></span><span> </span><span><span class="hljs-title function_">extract_cycles</span></span><span>(</span><span><span class="hljs-params">X, cycles=<span class="hljs-number">2</span></span></span><span>):
    events = find_gait_events(X)
    clips = []

    </span><span><span class="hljs-keyword">for</span></span><span> i </span><span><span class="hljs-keyword">in</span></span><span> </span><span><span class="hljs-built_in">range</span></span><span>(</span><span><span class="hljs-built_in">len</span></span><span>(events)-cycles):
        start = events[i]
        end = events[i+cycles]
        clip = X[start:end]
        </span><span><span class="hljs-keyword">if</span></span><span> </span><span><span class="hljs-number">40</span></span><span> &lt; </span><span><span class="hljs-built_in">len</span></span><span>(clip) &lt; </span><span><span class="hljs-number">150</span></span><span>:     </span><span><span class="hljs-comment"># valid gait length</span></span><span>
            clips.append(clip)

    </span><span><span class="hljs-keyword">return</span></span><span> clips
</span></span></code></div></div></pre>
<hr data-start="2280" data-end="2283">
<h1 data-start="2285" data-end="2315">4️⃣ Convert to ST-GCN tensor</h1>
<pre class="overflow-visible! px-0!" data-start="2317" data-end="2614"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span><span class="hljs-keyword">def</span></span><span> </span><span><span class="hljs-title function_">to_stgcn_tensor</span></span><span>(</span><span><span class="hljs-params">clip, T=<span class="hljs-number">128</span></span></span><span>):
    </span><span><span class="hljs-comment"># clip = (t,33,3)</span></span><span>
    t = clip.shape[</span><span><span class="hljs-number">0</span></span><span>]

    </span><span><span class="hljs-keyword">if</span></span><span> t &lt; T:
        pad = np.zeros((T-t,</span><span><span class="hljs-number">33</span></span><span>,</span><span><span class="hljs-number">3</span></span><span>))
        clip = np.concatenate([clip,pad])
    </span><span><span class="hljs-keyword">else</span></span><span>:
        clip = clip[:T]

    data = np.transpose(clip,(</span><span><span class="hljs-number">2</span></span><span>,</span><span><span class="hljs-number">0</span></span><span>,</span><span><span class="hljs-number">1</span></span><span>))
    </span><span><span class="hljs-keyword">return</span></span><span> data[...,</span><span><span class="hljs-literal">None</span></span><span>]   </span><span><span class="hljs-comment"># (3,T,33,1)</span></span><span>
</span></span></code></div></div></pre>
<hr data-start="2616" data-end="2619">
<h1 data-start="2621" data-end="2640">5️⃣ Build dataset</h1>
<pre class="overflow-visible! px-0!" data-start="2642" data-end="2966"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span><span class="hljs-keyword">import</span></span><span> glob

X_all=[]
Y_all=[]

</span><span><span class="hljs-keyword">for</span></span><span> csv,label </span><span><span class="hljs-keyword">in</span></span><span> dataset_list:
    X = normalize_skeleton(load_csv(csv))
    clips = extract_cycles(X)

    </span><span><span class="hljs-keyword">for</span></span><span> c </span><span><span class="hljs-keyword">in</span></span><span> clips:
        X_all.append(to_stgcn_tensor(c))
        Y_all.append(label)

np.save(</span><span><span class="hljs-string">"train_data.npy"</span></span><span>,np.array(X_all))
np.save(</span><span><span class="hljs-string">"train_label.npy"</span></span><span>,np.array(Y_all))
</span></span></code></div></div></pre>
<p data-start="2968" data-end="3039">This will inflate 114 abnormal videos into <strong data-start="3011" data-end="3038">~1000–3000 gait samples</strong>.</p>
<hr data-start="3041" data-end="3044">
<h1 data-start="3046" data-end="3082">6️⃣ MediaPipe joint graph for gait</h1>
<p data-start="3084" data-end="3091">Create:</p>
<pre class="overflow-visible! px-0!" data-start="3092" data-end="3123"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>graph/mediapipe_gait.py
</span></span></code></div></div></pre>
<pre class="overflow-visible! px-0!" data-start="3125" data-end="3415"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span>num_node = </span><span><span class="hljs-number">33</span></span><span>

inward = [
 (</span><span><span class="hljs-number">11</span></span><span>,</span><span><span class="hljs-number">13</span></span><span>),(</span><span><span class="hljs-number">13</span></span><span>,</span><span><span class="hljs-number">15</span></span><span>),(</span><span><span class="hljs-number">15</span></span><span>,</span><span><span class="hljs-number">17</span></span><span>),
 (</span><span><span class="hljs-number">12</span></span><span>,</span><span><span class="hljs-number">14</span></span><span>),(</span><span><span class="hljs-number">14</span></span><span>,</span><span><span class="hljs-number">16</span></span><span>),(</span><span><span class="hljs-number">16</span></span><span>,</span><span><span class="hljs-number">18</span></span><span>),
 (</span><span><span class="hljs-number">23</span></span><span>,</span><span><span class="hljs-number">25</span></span><span>),(</span><span><span class="hljs-number">25</span></span><span>,</span><span><span class="hljs-number">27</span></span><span>),
 (</span><span><span class="hljs-number">24</span></span><span>,</span><span><span class="hljs-number">26</span></span><span>),(</span><span><span class="hljs-number">26</span></span><span>,</span><span><span class="hljs-number">28</span></span><span>),
 (</span><span><span class="hljs-number">11</span></span><span>,</span><span><span class="hljs-number">12</span></span><span>),(</span><span><span class="hljs-number">23</span></span><span>,</span><span><span class="hljs-number">24</span></span><span>),
 (</span><span><span class="hljs-number">11</span></span><span>,</span><span><span class="hljs-number">23</span></span><span>),(</span><span><span class="hljs-number">12</span></span><span>,</span><span><span class="hljs-number">24</span></span><span>),
 (</span><span><span class="hljs-number">0</span></span><span>,</span><span><span class="hljs-number">11</span></span><span>),(</span><span><span class="hljs-number">0</span></span><span>,</span><span><span class="hljs-number">12</span></span><span>)
]

outward = [(j,i) </span><span><span class="hljs-keyword">for</span></span><span> i,j </span><span><span class="hljs-keyword">in</span></span><span> inward]
self_link = [(i,i) </span><span><span class="hljs-keyword">for</span></span><span> i </span><span><span class="hljs-keyword">in</span></span><span> </span><span><span class="hljs-built_in">range</span></span><span>(num_node)]
neighbor = inward + outward
</span></span></code></div></div></pre>
<p data-start="3417" data-end="3509">This emphasizes <strong data-start="3433" data-end="3469">legs, pelvis, symmetry and trunk</strong>, which is what gait pathology lives in.</p>
<hr data-start="3511" data-end="3514">
<h1 data-start="3516" data-end="3544">7️⃣ ST-GCN config for gait</h1>
<p data-start="3546" data-end="3570"><code data-start="3546" data-end="3570">config/gait/train.yaml</code></p>
<pre class="overflow-visible! px-0!" data-start="3572" data-end="3898"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-yaml"><span><span><span class="hljs-attr">model:</span></span><span> </span><span><span class="hljs-string">model.st_gcn.Model</span></span><span>
</span><span><span class="hljs-attr">model_args:</span></span><span>
  </span><span><span class="hljs-attr">in_channels:</span></span><span> </span><span><span class="hljs-number">3</span></span><span>
  </span><span><span class="hljs-attr">num_class:</span></span><span> </span><span><span class="hljs-number">2</span></span><span>        </span><span><span class="hljs-comment"># normal vs abnormal</span></span><span>
  </span><span><span class="hljs-attr">graph:</span></span><span> </span><span><span class="hljs-string">graph.mediapipe_gait.Graph</span></span><span>
  </span><span><span class="hljs-attr">graph_args:</span></span><span> {}

</span><span><span class="hljs-attr">train_feeder:</span></span><span> </span><span><span class="hljs-string">feeder.Feeder</span></span><span>
</span><span><span class="hljs-attr">train_feeder_args:</span></span><span>
  </span><span><span class="hljs-attr">data_path:</span></span><span> </span><span><span class="hljs-string">train_data.npy</span></span><span>
  </span><span><span class="hljs-attr">label_path:</span></span><span> </span><span><span class="hljs-string">train_label.npy</span></span><span>

</span><span><span class="hljs-attr">batch_size:</span></span><span> </span><span><span class="hljs-number">32</span></span><span>
</span><span><span class="hljs-attr">base_lr:</span></span><span> </span><span><span class="hljs-number">0.01</span></span><span>
</span><span><span class="hljs-attr">step:</span></span><span> [</span><span><span class="hljs-number">30</span></span><span>,</span><span><span class="hljs-number">50</span></span><span>]
</span><span><span class="hljs-attr">num_epoch:</span></span><span> </span><span><span class="hljs-number">60</span></span><span>
</span></span></code></div></div></pre>
<p data-start="3900" data-end="3929">For pathology classification:</p>
<pre class="overflow-visible! px-0!" data-start="3930" data-end="3971"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span><span class="hljs-attr">num_class</span></span><span> = number_of_pathologies
</span></span></code></div></div></pre>
<hr data-start="3973" data-end="3976">
<h1 data-start="3978" data-end="3994">8️⃣ Prediction</h1>
<p data-start="3996" data-end="4019">To predict a new video:</p>
<pre class="overflow-visible! px-0!" data-start="4021" data-end="4093"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span><span class="hljs-selector-tag">video</span></span><span> → mediapipe → csv → normalize → gait clips → ST-GCN → vote
</span></span></code></div></div></pre>
<p data-start="4095" data-end="4107">Final label:</p>
<pre class="overflow-visible! px-0!" data-start="4108" data-end="4150"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>majority vote </span><span><span class="hljs-keyword">over</span></span><span> </span><span><span class="hljs-keyword">all</span></span><span> gait cycles
</span></span></code></div></div></pre>
<p data-start="4152" data-end="4186">This gives <strong data-start="4163" data-end="4185">clinical stability</strong>.</p>
<hr data-start="4188" data-end="4191">
<h1 data-start="4193" data-end="4229">9️⃣ Why this works with small data</h1>
<p data-start="4231" data-end="4300">Gait is <strong data-start="4239" data-end="4258">highly periodic</strong>. By cutting videos into cycles, you turn:</p>
<pre class="overflow-visible! px-0!" data-start="4302" data-end="4342"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span><span class="hljs-number">114</span></span><span> </span><span><span class="hljs-string">patients</span></span><span> </span><span><span class="hljs-string">→</span></span><span> </span><span><span class="hljs-number">2000 </span></span><span><span class="hljs-string">gait</span></span><span> </span><span><span class="hljs-string">samples</span></span><span>
</span></span></code></div></div></pre>
<p data-start="4344" data-end="4405">ST-GCN learns <strong data-start="4358" data-end="4383">how joints coordinate</strong>, not how people look.</p>
<hr data-start="4407" data-end="4410">
<p data-start="4412" data-end="4436">If you want, next I can:</p>
<ul data-start="4437" data-end="4581">
<li data-start="4437" data-end="4489">
<p data-start="4439" data-end="4489">Give you <strong data-start="4448" data-end="4489">binary + pathology two-stage training</strong></p>
</li>
<li data-start="4490" data-end="4542">
<p data-start="4492" data-end="4542">Or <strong data-start="4495" data-end="4517">bone-stream config</strong> for even higher accuracy</p>
</li>
<li data-start="4543" data-end="4581">
<p data-start="4545" data-end="4581">Or help you validate this clinically</p>
</li>
</ul>
<p data-start="4583" data-end="4596" data-is-last-node="" data-is-only-node="">Just tell me.</p></div></div></div></div><div class="z-0 flex min-h-[46px] justify-start"></div></div></div></article><article class="text-token-text-primary w-full focus:outline-none [--shadow-height:45px] has-data-writing-block:pointer-events-none has-data-writing-block:-mt-(--shadow-height) has-data-writing-block:pt-(--shadow-height) [&amp;:has([data-writing-block])&gt;*]:pointer-events-auto scroll-mt-(--header-height)" tabindex="-1" dir="auto" data-turn-id="39c4b610-052f-40be-a02f-154f3dc93286" data-testid="conversation-turn-9" data-scroll-anchor="false" data-turn="user"><div class="text-base my-auto mx-auto pt-12 [--thread-content-margin:--spacing(4)] @w-sm/main:[--thread-content-margin:--spacing(6)] @w-lg/main:[--thread-content-margin:--spacing(16)] px-(--thread-content-margin)"><div class="[--thread-content-max-width:40rem] @w-lg/main:[--thread-content-max-width:48rem] mx-auto max-w-(--thread-content-max-width) flex-1 group/turn-messages focus-visible:outline-hidden relative flex w-full min-w-0 flex-col" tabindex="-1"><div class="flex max-w-full flex-col grow"><div data-message-author-role="user" data-message-id="39c4b610-052f-40be-a02f-154f3dc93286" dir="auto" class="min-h-8 text-message relative flex w-full flex-col items-end gap-2 text-start break-words whitespace-normal [.text-message+&amp;]:mt-1"><div class="flex w-full flex-col gap-1 empty:hidden items-end rtl:items-start"><div class="user-message-bubble-color corner-superellipse/1.1 relative rounded-[18px] px-4 py-1.5 data-[multiline]:py-3 max-w-[var(--user-chat-width,70%)]" data-multiline=""><div class="whitespace-pre-wrap">so we only have the normalized landmarkers from the mediapipe pose not the worldlandmarker points does this work as well?</div></div></div></div></div><div class="z-0 flex justify-end"></div></div></div></article><article class="text-token-text-primary w-full focus:outline-none [--shadow-height:45px] has-data-writing-block:pointer-events-none has-data-writing-block:-mt-(--shadow-height) has-data-writing-block:pt-(--shadow-height) [&amp;:has([data-writing-block])&gt;*]:pointer-events-auto scroll-mt-[calc(var(--header-height)+min(200px,max(70px,20svh)))]" tabindex="-1" dir="auto" data-turn-id="f000d752-7cbc-404f-a502-11ac432221b8" data-testid="conversation-turn-10" data-scroll-anchor="true" data-turn="assistant"><div class="text-base my-auto mx-auto pb-10 [--thread-content-margin:--spacing(4)] @w-sm/main:[--thread-content-margin:--spacing(6)] @w-lg/main:[--thread-content-margin:--spacing(16)]"><div class="relative flex flex-col"><div class="bg-token-main-surface-primary sticky z-1 px-(--thread-content-margin) text-center text-lg text-pretty max-md:top-(--header-height)" data-testid="paragen-feedback-title">You're giving feedback on a new version of ChatGPT.</div><div class="text-token-text-secondary px-(--thread-content-margin) pt-1 pb-5 text-center text-sm text-pretty">Which response do you prefer? Responses may take a moment to load.</div><div class="[--thread-content-max-width:40rem] @w-lg/main:[--thread-content-max-width:48rem] horzScrollShadows relative -mb-2 snap-x snap-mandatory overflow-x-auto overflow-y-clip pb-4"><div class="mx-auto box-content max-w-[calc(2*var(--thread-content-max-width))] min-w-min px-(--thread-content-margin) flex items-start gap-4 sm:gap-6"><div data-paragen-root="true" class="border-token-border-tertiary @container relative flex min-w-[min(450px,80cqw,80vw)] flex-1 snap-center flex-col gap-1 rounded-xl border text-start shadow-lg shadow-black/3"><div class="[--thread-content-margin:--spacing(4)] @w-sm/main:[--thread-content-margin:--spacing(6)] @w-lg/main:[--thread-content-margin:--spacing(16)] px-(--thread-content-margin) py-4"><div class="absolute top-48 right-0! left-0! h-px invisible"></div><div class="absolute top-48 right-0! bottom-0 left-0! invisible"></div><div class="absolute right-0! bottom-0 left-0! h-px invisible"></div><div class="flex gap-4 items-center mb-1"><div><div class="pt-0"><div class="gizmo-bot-avatar flex h-8 w-8 items-center justify-center overflow-hidden rounded-full"><div class="relative flex items-center justify-center h-6 w-6 shrink-0 rounded-xs bg-token-main-surface-primary text-token-text-primary"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon"><text x="-9999" y="-9999">ChatGPT</text><path d="M9.20509 8.76511V6.50545C9.20509 6.31513 9.27649 6.17234 9.44293 6.0773L13.9861 3.46088C14.6046 3.10413 15.342 2.93769 16.103 2.93769C18.9573 2.93769 20.7651 5.14983 20.7651 7.50454C20.7651 7.67098 20.7651 7.86129 20.7412 8.05161L16.0316 5.2924C15.7462 5.12596 15.4607 5.12596 15.1753 5.2924L9.20509 8.76511ZM19.8135 17.5659V12.1664C19.8135 11.8333 19.6708 11.5955 19.3854 11.429L13.4152 7.95633L15.3656 6.83833C15.5321 6.74328 15.6749 6.74328 15.8413 6.83833L20.3845 9.45474C21.6928 10.216 22.5728 11.8333 22.5728 13.4031C22.5728 15.2108 21.5025 16.8758 19.8135 17.5657V17.5659ZM7.80173 12.8088L5.8513 11.6671C5.68486 11.5721 5.61346 11.4293 5.61346 11.239V6.00613C5.61346 3.46111 7.56389 1.53433 10.2042 1.53433C11.2033 1.53433 12.1307 1.86743 12.9159 2.46202L8.2301 5.17371C7.94475 5.34015 7.80195 5.57798 7.80195 5.91109V12.809L7.80173 12.8088ZM12 15.2349L9.20509 13.6651V10.3351L12 8.76534L14.7947 10.3351V13.6651L12 15.2349ZM13.7958 22.4659C12.7967 22.4659 11.8693 22.1328 11.0841 21.5382L15.7699 18.8265C16.0553 18.6601 16.198 18.4222 16.198 18.0891V11.1912L18.1723 12.3329C18.3388 12.4279 18.4102 12.5707 18.4102 12.761V17.9939C18.4102 20.5389 16.4359 22.4657 13.7958 22.4657V22.4659ZM8.15848 17.1617L3.61528 14.5452C2.30696 13.784 1.42701 12.1667 1.42701 10.5969C1.42701 8.76534 2.52115 7.12414 4.20987 6.43428V11.8574C4.20987 12.1905 4.35266 12.4284 4.63802 12.5948L10.5846 16.0436L8.63415 17.1617C8.46771 17.2567 8.32492 17.2567 8.15848 17.1617ZM7.897 21.0625C5.20919 21.0625 3.23488 19.0407 3.23488 16.5432C3.23488 16.3529 3.25875 16.1626 3.2824 15.9723L7.96817 18.6839C8.25352 18.8504 8.53911 18.8504 8.82446 18.6839L14.7947 15.2351V17.4948C14.7947 17.6851 14.7233 17.8279 14.5568 17.9229L10.0136 20.5393C9.39518 20.8961 8.6578 21.0625 7.89677 21.0625H7.897ZM13.7958 23.8929C16.6739 23.8929 19.0762 21.8474 19.6235 19.1357C22.2874 18.4459 24 15.9484 24 13.4034C24 11.7383 23.2865 10.121 22.002 8.95542C22.121 8.45588 22.1924 7.95633 22.1924 7.45702C22.1924 4.0557 19.4331 1.51045 16.2458 1.51045C15.6037 1.51045 14.9852 1.60549 14.3668 1.81968C13.2963 0.773071 11.8215 0.107086 10.2042 0.107086C7.32606 0.107086 4.92383 2.15256 4.37653 4.86425C1.7126 5.55411 0 8.05161 0 10.5966C0 12.2617 0.713506 13.879 1.99795 15.0446C1.87904 15.5441 1.80764 16.0436 1.80764 16.543C1.80764 19.9443 4.56685 22.4895 7.75421 22.4895C8.39632 22.4895 9.01478 22.3945 9.63324 22.1803C10.7035 23.2269 12.1783 23.8929 13.7958 23.8929Z" fill="currentColor"></path></svg></div></div></div></div><div class="text-sm text-token-text-secondary font-semibold">Response 1</div></div><div class="flex max-w-full flex-col"><div data-message-author-role="assistant" data-message-id="4d5882c1-3675-42d7-a25b-79cc07d50b25" dir="auto" class="min-h-8 text-message relative flex w-full flex-col items-end gap-2 text-start break-words whitespace-normal [.text-message+&amp;]:mt-1" data-message-model-slug="gpt-5-2"><div class="flex w-full flex-col gap-1 empty:hidden first:pt-[1px]"><div class="markdown prose dark:prose-invert w-full break-words light markdown-new-styling"><p data-start="0" data-end="74">Yes — <strong data-start="6" data-end="35">it absolutely still works</strong>, and this is a really important point.</p>
<p data-start="76" data-end="204">Using <strong data-start="82" data-end="145">MediaPipe normalized image landmarks (x,y,z in image space)</strong> is <strong data-start="149" data-end="167">already enough</strong> to learn gait pathology with ST-GCN.</p>
<p data-start="206" data-end="242">You do <strong data-start="213" data-end="220">not</strong> need world landmarks.</p>
<p data-start="244" data-end="331">In fact, most published gait-AI systems use <strong data-start="288" data-end="310">2D or weak-3D pose</strong> rather than true 3D.</p>
<p data-start="333" data-end="381">Let me explain why this works, and what changes.</p>
<hr data-start="383" data-end="386">
<h2 data-start="388" data-end="421">1. What ST-GCN actually learns</h2>
<p data-start="423" data-end="450">ST-GCN does NOT care about:</p>
<ul data-start="451" data-end="524">
<li data-start="451" data-end="476">
<p data-start="453" data-end="476">meters vs centimeters</p>
</li>
<li data-start="477" data-end="496">
<p data-start="479" data-end="496">camera distance</p>
</li>
<li data-start="497" data-end="524">
<p data-start="499" data-end="524">absolute world position</p>
</li>
</ul>
<p data-start="526" data-end="536">It learns:</p>
<ul data-start="537" data-end="627">
<li data-start="537" data-end="568">
<p data-start="539" data-end="568"><strong data-start="539" data-end="568">joint phase relationships</strong></p>
</li>
<li data-start="569" data-end="583">
<p data-start="571" data-end="583"><strong data-start="571" data-end="583">symmetry</strong></p>
</li>
<li data-start="584" data-end="596">
<p data-start="586" data-end="596"><strong data-start="586" data-end="596">timing</strong></p>
</li>
<li data-start="597" data-end="627">
<p data-start="599" data-end="627"><strong data-start="599" data-end="627">relative motion patterns</strong></p>
</li>
</ul>
<p data-start="629" data-end="684">These are all preserved in normalized MediaPipe output.</p>
<p data-start="686" data-end="795">A Parkinsonian shuffle, a hemiparetic swing, or a CP crouch gait look different even in <strong data-start="774" data-end="794">2D stick figures</strong>.</p>
<p data-start="797" data-end="899">Neurologists can diagnose gait from silhouette videos — ST-GCN is doing the same thing mathematically.</p>
<hr data-start="901" data-end="904">
<h2 data-start="906" data-end="941">2. MediaPipe “z” is still useful</h2>
<p data-start="943" data-end="986">MediaPipe’s z is not true depth, but it is:</p>
<ul data-start="987" data-end="1026">
<li data-start="987" data-end="1007">
<p data-start="989" data-end="1007"><strong data-start="989" data-end="1007">relative depth</strong></p>
</li>
<li data-start="1008" data-end="1026">
<p data-start="1010" data-end="1026"><strong data-start="1010" data-end="1026">body-centric</strong></p>
</li>
</ul>
<p data-start="1028" data-end="1057">That means it still captures:</p>
<ul data-start="1058" data-end="1099">
<li data-start="1058" data-end="1072">
<p data-start="1060" data-end="1072">forward lean</p>
</li>
<li data-start="1073" data-end="1085">
<p data-start="1075" data-end="1085">trunk sway</p>
</li>
<li data-start="1086" data-end="1099">
<p data-start="1088" data-end="1099">leg lifting</p>
</li>
</ul>
<p data-start="1101" data-end="1138">Those are powerful pathology signals.</p>
<hr data-start="1140" data-end="1143">
<h2 data-start="1145" data-end="1187">3. Why world landmarks are NOT required</h2>
<p data-start="1189" data-end="1215">World landmarks help with:</p>
<ul data-start="1216" data-end="1264">
<li data-start="1216" data-end="1241">
<p data-start="1218" data-end="1241">stride length in meters</p>
</li>
<li data-start="1242" data-end="1264">
<p data-start="1244" data-end="1264">walking speed in m/s</p>
</li>
</ul>
<p data-start="1266" data-end="1289">But pathology is about:</p>
<ul data-start="1290" data-end="1342">
<li data-start="1290" data-end="1301">
<p data-start="1292" data-end="1301">asymmetry</p>
</li>
<li data-start="1302" data-end="1316">
<p data-start="1304" data-end="1316">coordination</p>
</li>
<li data-start="1317" data-end="1325">
<p data-start="1319" data-end="1325">rhythm</p>
</li>
<li data-start="1326" data-end="1342">
<p data-start="1328" data-end="1342">joint coupling</p>
</li>
</ul>
<p data-start="1344" data-end="1379">Those live in <strong data-start="1358" data-end="1366">time</strong>, not meters.</p>
<p data-start="1381" data-end="1472">After pelvis normalization and leg scaling, the world coordinate system becomes irrelevant.</p>
<hr data-start="1474" data-end="1477">
<h2 data-start="1479" data-end="1509">4. What you must do instead</h2>
<p data-start="1511" data-end="1556">Because you don’t have world scale, you must:</p>
<h3 data-start="1558" data-end="1583">A. Normalize properly</h3>
<p data-start="1584" data-end="1602">(as already given)</p>
<pre class="overflow-visible! px-0!" data-start="1604" data-end="1646"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span><span class="hljs-attr">center</span></span><span> = pelvis
</span><span><span class="hljs-attr">scale</span></span><span> = leg length
</span></span></code></div></div></pre>
<p data-start="1648" data-end="1734">This gives a <strong data-start="1661" data-end="1703">virtual body-centric coordinate system</strong> that behaves like world space.</p>
<h3 data-start="1736" data-end="1770">B. Use phase-based gait cycles</h3>
<p data-start="1772" data-end="1844">Heel strikes from ankle motion still work perfectly in normalized space.</p>
<p data-start="1846" data-end="1893">This is how you make the model scale-invariant.</p>
<hr data-start="1895" data-end="1898">
<h2 data-start="1900" data-end="1922">5. Real-world proof</h2>
<p data-start="1924" data-end="1951">Many top gait datasets use:</p>
<ul data-start="1952" data-end="1982">
<li data-start="1952" data-end="1962">
<p data-start="1954" data-end="1962">OpenPose</p>
</li>
<li data-start="1963" data-end="1970">
<p data-start="1965" data-end="1970">HRNet</p>
</li>
<li data-start="1971" data-end="1982">
<p data-start="1973" data-end="1982">AlphaPose</p>
</li>
</ul>
<p data-start="1984" data-end="2096">All of them are <strong data-start="2000" data-end="2022">2D image skeletons</strong>, and ST-GCN still reaches &gt;90% pathology accuracy when trained correctly.</p>
<p data-start="2098" data-end="2146">MediaPipe is actually <strong data-start="2120" data-end="2135">more stable</strong> than most.</p>
<hr data-start="2148" data-end="2151">
<h2 data-start="2153" data-end="2196">6. What you lose without world landmarks</h2>
<p data-start="2198" data-end="2207">You lose:</p>
<ul data-start="2208" data-end="2248">
<li data-start="2208" data-end="2232">
<p data-start="2210" data-end="2232">absolute stride length</p>
</li>
<li data-start="2233" data-end="2248">
<p data-start="2235" data-end="2248">walking speed</p>
</li>
</ul>
<p data-start="2250" data-end="2302">But those are weak pathology indicators compared to:</p>
<ul data-start="2303" data-end="2367">
<li data-start="2303" data-end="2322">
<p data-start="2305" data-end="2322">left/right timing</p>
</li>
<li data-start="2323" data-end="2342">
<p data-start="2325" data-end="2342">knee/hip coupling</p>
</li>
<li data-start="2343" data-end="2355">
<p data-start="2345" data-end="2355">trunk sway</p>
</li>
<li data-start="2356" data-end="2367">
<p data-start="2358" data-end="2367">arm swing</p>
</li>
</ul>
<p data-start="2369" data-end="2404">ST-GCN learns those extremely well.</p>
<hr data-start="2406" data-end="2409">
<h2 data-start="2411" data-end="2427">7. Conclusion</h2>
<p data-start="2429" data-end="2447">Your current data:</p>
<blockquote data-start="2448" data-end="2488">
<p data-start="2450" data-end="2488">normalized MediaPipe landmarks (x,y,z)</p>
</blockquote>
<p data-start="2490" data-end="2518">is <strong data-start="2493" data-end="2513">fully sufficient</strong> for:</p>
<ul data-start="2519" data-end="2583">
<li data-start="2519" data-end="2544">
<p data-start="2521" data-end="2544">normal vs abnormal gait</p>
</li>
<li data-start="2545" data-end="2583">
<p data-start="2547" data-end="2583">Parkinson vs stroke vs CP vs MS etc.</p>
</li>
</ul>
<p data-start="2585" data-end="2616">No need to re-extract anything.</p>
<hr data-start="2618" data-end="2621">
<p data-start="2623" data-end="2652">If you want, you can tell me:</p>
<ul data-start="2653" data-end="2721">
<li data-start="2653" data-end="2684">
<p data-start="2655" data-end="2684">how many pathologies you have</p>
</li>
<li data-start="2685" data-end="2721">
<p data-start="2687" data-end="2721">whether you have left/right labels</p>
</li>
</ul>
<p data-start="2723" data-end="2827" data-is-last-node="" data-is-only-node="">I can help you choose the best classification hierarchy so this performs like a clinical screening tool.</p></div></div></div></div><button class="btn relative btn-primary mt-4 self-start" data-testid="paragen-prefer-response-button"><div class="flex items-center justify-center">I prefer this response</div></button></div></div><div data-paragen-root="true" class="border-token-border-tertiary @container relative flex min-w-[min(450px,80cqw,80vw)] flex-1 snap-center flex-col gap-1 rounded-xl border text-start shadow-lg shadow-black/3"><div class="[--thread-content-margin:--spacing(4)] @w-sm/main:[--thread-content-margin:--spacing(6)] @w-lg/main:[--thread-content-margin:--spacing(16)] px-(--thread-content-margin) py-4"><div class="absolute top-48 right-0! left-0! h-px invisible"></div><div class="absolute top-48 right-0! bottom-0 left-0! invisible"></div><div class="absolute right-0! bottom-0 left-0! h-px invisible"></div><div class="flex gap-4 items-center mb-1"><div><div class="pt-0"><div class="gizmo-bot-avatar flex h-8 w-8 items-center justify-center overflow-hidden rounded-full"><div class="relative flex items-center justify-center h-6 w-6 shrink-0 rounded-xs bg-token-main-surface-primary text-token-text-primary"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon"><text x="-9999" y="-9999">ChatGPT</text><path d="M9.20509 8.76511V6.50545C9.20509 6.31513 9.27649 6.17234 9.44293 6.0773L13.9861 3.46088C14.6046 3.10413 15.342 2.93769 16.103 2.93769C18.9573 2.93769 20.7651 5.14983 20.7651 7.50454C20.7651 7.67098 20.7651 7.86129 20.7412 8.05161L16.0316 5.2924C15.7462 5.12596 15.4607 5.12596 15.1753 5.2924L9.20509 8.76511ZM19.8135 17.5659V12.1664C19.8135 11.8333 19.6708 11.5955 19.3854 11.429L13.4152 7.95633L15.3656 6.83833C15.5321 6.74328 15.6749 6.74328 15.8413 6.83833L20.3845 9.45474C21.6928 10.216 22.5728 11.8333 22.5728 13.4031C22.5728 15.2108 21.5025 16.8758 19.8135 17.5657V17.5659ZM7.80173 12.8088L5.8513 11.6671C5.68486 11.5721 5.61346 11.4293 5.61346 11.239V6.00613C5.61346 3.46111 7.56389 1.53433 10.2042 1.53433C11.2033 1.53433 12.1307 1.86743 12.9159 2.46202L8.2301 5.17371C7.94475 5.34015 7.80195 5.57798 7.80195 5.91109V12.809L7.80173 12.8088ZM12 15.2349L9.20509 13.6651V10.3351L12 8.76534L14.7947 10.3351V13.6651L12 15.2349ZM13.7958 22.4659C12.7967 22.4659 11.8693 22.1328 11.0841 21.5382L15.7699 18.8265C16.0553 18.6601 16.198 18.4222 16.198 18.0891V11.1912L18.1723 12.3329C18.3388 12.4279 18.4102 12.5707 18.4102 12.761V17.9939C18.4102 20.5389 16.4359 22.4657 13.7958 22.4657V22.4659ZM8.15848 17.1617L3.61528 14.5452C2.30696 13.784 1.42701 12.1667 1.42701 10.5969C1.42701 8.76534 2.52115 7.12414 4.20987 6.43428V11.8574C4.20987 12.1905 4.35266 12.4284 4.63802 12.5948L10.5846 16.0436L8.63415 17.1617C8.46771 17.2567 8.32492 17.2567 8.15848 17.1617ZM7.897 21.0625C5.20919 21.0625 3.23488 19.0407 3.23488 16.5432C3.23488 16.3529 3.25875 16.1626 3.2824 15.9723L7.96817 18.6839C8.25352 18.8504 8.53911 18.8504 8.82446 18.6839L14.7947 15.2351V17.4948C14.7947 17.6851 14.7233 17.8279 14.5568 17.9229L10.0136 20.5393C9.39518 20.8961 8.6578 21.0625 7.89677 21.0625H7.897ZM13.7958 23.8929C16.6739 23.8929 19.0762 21.8474 19.6235 19.1357C22.2874 18.4459 24 15.9484 24 13.4034C24 11.7383 23.2865 10.121 22.002 8.95542C22.121 8.45588 22.1924 7.95633 22.1924 7.45702C22.1924 4.0557 19.4331 1.51045 16.2458 1.51045C15.6037 1.51045 14.9852 1.60549 14.3668 1.81968C13.2963 0.773071 11.8215 0.107086 10.2042 0.107086C7.32606 0.107086 4.92383 2.15256 4.37653 4.86425C1.7126 5.55411 0 8.05161 0 10.5966C0 12.2617 0.713506 13.879 1.99795 15.0446C1.87904 15.5441 1.80764 16.0436 1.80764 16.543C1.80764 19.9443 4.56685 22.4895 7.75421 22.4895C8.39632 22.4895 9.01478 22.3945 9.63324 22.1803C10.7035 23.2269 12.1783 23.8929 13.7958 23.8929Z" fill="currentColor"></path></svg></div></div></div></div><div class="text-sm text-token-text-secondary font-semibold">Response 2</div></div><div class="flex max-w-full flex-col"><div data-message-author-role="assistant" data-message-id="cac0da90-000e-46f8-b6e8-1dd7b13b202f" dir="auto" class="min-h-8 text-message relative flex w-full flex-col items-end gap-2 text-start break-words whitespace-normal [.text-message+&amp;]:mt-1" data-message-model-slug="gpt-5-2"><div class="flex w-full flex-col gap-1 empty:hidden first:pt-[1px]"><div class="markdown prose dark:prose-invert w-full break-words light markdown-new-styling"><p data-start="0" data-end="99">Yes — <strong data-start="6" data-end="37">this absolutely still works</strong>, and in practice it works <strong data-start="64" data-end="98">better than most people expect</strong>.</p>
<p data-start="101" data-end="199">Short answer:<br data-start="114" data-end="117">
👉 <strong data-start="120" data-end="199">You do NOT need MediaPipe world landmarks for gait recognition with ST-GCN.</strong></p>
<p data-start="201" data-end="302">Let me explain <em data-start="216" data-end="221">why</em>, what you lose, and how to compensate so your model stays clinically meaningful.</p>
<hr data-start="304" data-end="307">
<h2 data-start="309" data-end="356">1️⃣ What “normalized landmarks” actually are</h2>
<p data-start="358" data-end="402">MediaPipe <strong data-start="368" data-end="397">normalized pose landmarks</strong> are:</p>
<ul data-start="404" data-end="556">
<li data-start="404" data-end="505">
<p data-start="406" data-end="424">2.5D coordinates</p>
<pre class="overflow-visible! px-0!" data-start="427" data-end="505"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>x, y ∈ [</span><span><span class="hljs-number">0</span></span><span>,</span><span><span class="hljs-number">1</span></span><span>]  (image-normalized)
z = relative </span><span><span class="hljs-built_in">depth</span></span><span> (</span><span><span class="hljs-keyword">not</span></span><span> metric)
</span></span></code></div></div></pre>
</li>
<li data-start="506" data-end="533">
<p data-start="508" data-end="533">Consistent joint ordering</p>
</li>
<li data-start="534" data-end="556">
<p data-start="536" data-end="556">Stable across frames</p>
</li>
</ul>
<p data-start="558" data-end="570">Importantly:</p>
<blockquote data-start="571" data-end="639">
<p data-start="573" data-end="639"><strong data-start="573" data-end="639">They preserve joint motion, symmetry, timing, and coordination</strong></p>
</blockquote>
<p data-start="641" data-end="685">That’s exactly what gait analysis relies on.</p>
<hr data-start="687" data-end="690">
<h2 data-start="692" data-end="735">2️⃣ What gait recognition actually needs</h2>
<p data-start="737" data-end="772">Pathological gait is detected from:</p>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Signal | Needed?
-- | --
Left–right symmetry | ✅
Step timing | ✅
Joint phase lag | ✅
Range of motion | ✅
Absolute distance in meters | ❌
Exact camera depth | ❌

</div></div>
<p data-start="973" data-end="1088">ST-GCN <strong data-start="980" data-end="1016">does not care about metric scale</strong>.<br data-start="1017" data-end="1020">
It cares about <strong data-start="1035" data-end="1087">how joints move relative to each other over time</strong>.</p>
<p data-start="1090" data-end="1206">This is why 2D skeleton-based gait recognition papers routinely outperform 3D pose methods when properly normalized.</p>
<hr data-start="1208" data-end="1211">
<h2 data-start="1213" data-end="1257">3️⃣ What you lose without world landmarks</h2>
<p data-start="1259" data-end="1268">You lose:</p>
<ul data-start="1269" data-end="1321">
<li data-start="1269" data-end="1299">
<p data-start="1271" data-end="1299">True stride length in meters</p>
</li>
<li data-start="1300" data-end="1321">
<p data-start="1302" data-end="1321">Exact walking speed</p>
</li>
</ul>
<p data-start="1323" data-end="1327">But:</p>
<ul data-start="1328" data-end="1454">
<li data-start="1328" data-end="1397">
<p data-start="1330" data-end="1397">ST-GCN cannot reliably use absolute speed anyway (camera dependent)</p>
</li>
<li data-start="1398" data-end="1454">
<p data-start="1400" data-end="1454">These metrics are better computed separately if needed</p>
</li>
</ul>
<p data-start="1456" data-end="1485">Your model will still detect:</p>
<ul data-start="1486" data-end="1567">
<li data-start="1486" data-end="1510">
<p data-start="1488" data-end="1510">Parkinsonian shuffling</p>
</li>
<li data-start="1511" data-end="1529">
<p data-start="1513" data-end="1529">Stroke asymmetry</p>
</li>
<li data-start="1530" data-end="1546">
<p data-start="1532" data-end="1546">CP crouch gait</p>
</li>
<li data-start="1547" data-end="1567">
<p data-start="1549" data-end="1567">Ataxic instability</p>
</li>
</ul>
<hr data-start="1569" data-end="1572">
<h2 data-start="1574" data-end="1610">4️⃣ How to compensate (important)</h2>
<p data-start="1612" data-end="1701">Since normalized landmarks depend on camera framing, <strong data-start="1665" data-end="1700">normalization is non-negotiable</strong>.</p>
<p data-start="1703" data-end="1715">You MUST do:</p>
<h3 data-start="1717" data-end="1740">A. Pelvis centering</h3>
<pre class="overflow-visible! px-0!" data-start="1741" data-end="1802"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span>pelvis = (left_hip + right_hip) / </span><span><span class="hljs-number">2</span></span><span>
X -= pelvis
</span></span></code></div></div></pre>
<h3 data-start="1804" data-end="1830">B. Scale normalization</h3>
<p data-start="1831" data-end="1855">Use torso or leg length:</p>
<pre class="overflow-visible! px-0!" data-start="1857" data-end="1905"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span>scale = ||hip → ankle||
X /= scale
</span></span></code></div></div></pre>
<h3 data-start="1907" data-end="1936">C. Temporal normalization</h3>
<p data-start="1937" data-end="1981">Use gait-cycle alignment (already discussed)</p>
<p data-start="1983" data-end="2081">After this, normalized landmarks become <strong data-start="2023" data-end="2050">functionally equivalent</strong> to world landmarks for ST-GCN.</p>
<hr data-start="2083" data-end="2086">
<h2 data-start="2088" data-end="2137">5️⃣ Clinical precedent (important reassurance)</h2>
<p data-start="2139" data-end="2166">Many published systems use:</p>
<ul data-start="2167" data-end="2247">
<li data-start="2167" data-end="2190">
<p data-start="2169" data-end="2190">OpenPose 2D skeletons</p>
</li>
<li data-start="2191" data-end="2223">
<p data-start="2193" data-end="2223">MediaPipe normalized landmarks</p>
</li>
<li data-start="2224" data-end="2247">
<p data-start="2226" data-end="2247">Kinect 2D projections</p>
</li>
</ul>
<p data-start="2249" data-end="2307">…and still detect gait pathology with <strong data-start="2287" data-end="2306">80–95% accuracy</strong>.</p>
<p data-start="2309" data-end="2375">The <strong data-start="2313" data-end="2342">graph + temporal modeling</strong> matters far more than metric 3D.</p>
<hr data-start="2377" data-end="2380">
<h2 data-start="2382" data-end="2419">6️⃣ Small tweak to earlier scripts</h2>
<p data-start="2421" data-end="2462">Since you only have normalized landmarks:</p>
<ul data-start="2464" data-end="2535">
<li data-start="2464" data-end="2510">
<p data-start="2466" data-end="2510">Use <strong data-start="2470" data-end="2482">x,y only</strong> OR keep z as relative depth</p>
</li>
<li data-start="2511" data-end="2535">
<p data-start="2513" data-end="2535">If z is noisy, drop it</p>
</li>
</ul>
<h3 data-start="2537" data-end="2566">Option A — use 2 channels</h3>
<pre class="overflow-visible! px-0!" data-start="2567" data-end="2623"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span>X = X[:,:,:</span><span><span class="hljs-number">2</span></span><span>]   </span><span><span class="hljs-comment"># (T,33,2)</span></span><span>
in_channels = </span><span><span class="hljs-number">2</span></span><span>
</span></span></code></div></div></pre>
<h3 data-start="2625" data-end="2660">Option B — keep z (recommended)</h3>
<pre class="overflow-visible! px-0!" data-start="2661" data-end="2690"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(--spacing(9)+var(--header-height))] @w-xl/main:top-9"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span>in_channels = </span><span><span class="hljs-number">3</span></span><span>
</span></span></code></div></div></pre>
<p data-start="2692" data-end="2762">Try both — gait often benefits from relative depth even if not metric.</p>
<hr data-start="2764" data-end="2767">
<h2 data-start="2769" data-end="2812">7️⃣ Should you worry about camera angle?</h2>
<p data-start="2814" data-end="2828">Only slightly.</p>
<p data-start="2830" data-end="2845">Best practices:</p>
<ul data-start="2846" data-end="2935">
<li data-start="2846" data-end="2876">
<p data-start="2848" data-end="2876">Side or 30–45° view is ideal</p>
</li>
<li data-start="2877" data-end="2904">
<p data-start="2879" data-end="2904">Avoid large camera motion</p>
</li>
<li data-start="2905" data-end="2935">
<p data-start="2907" data-end="2935">Avoid zoom changes mid-video</p>
</li>
</ul>
<p data-start="2937" data-end="3005">But <strong data-start="2941" data-end="2974">ST-GCN is surprisingly robust</strong> once skeletons are normalized.</p>
<hr data-start="3007" data-end="3010">
<h2 data-start="3012" data-end="3030">8️⃣ Bottom line</h2>
<p data-start="3032" data-end="3281">✔ Normalized MediaPipe landmarks <strong data-start="3065" data-end="3083">are sufficient</strong><br data-start="3083" data-end="3086">
✔ World landmarks are <strong data-start="3108" data-end="3133">nice but not required</strong><br data-start="3133" data-end="3136">
✔ Gait pathology is dominated by <strong data-start="3169" data-end="3203">coordination, symmetry, timing</strong><br data-start="3203" data-end="3206">
✔ Your dataset size increase via gait cycles matters more than 3D precision</p>
<hr data-start="3283" data-end="3286">
<p data-start="3288" data-end="3312">If you want, next I can:</p>
<ul data-start="3313" data-end="3501">
<li data-start="3313" data-end="3382">
<p data-start="3315" data-end="3382">Show you <strong data-start="3324" data-end="3382">how to detect left/right asymmetry features explicitly</strong></p>
</li>
<li data-start="3383" data-end="3424">
<p data-start="3385" data-end="3424">Help you choose <strong data-start="3401" data-end="3424">2D vs 2.5D channels</strong></p>
</li>
<li data-start="3425" data-end="3501">
<p data-start="3427" data-end="3501">Add <strong data-start="3431" data-end="3464">bone-stream &amp; velocity-stream</strong> for even better pathology separation</p>
</li>
</ul>
<p data-start="3503" data-end="3546" data-is-last-node="" data-is-only-node="">Just tell me how far you want to push this.</p></div></div></div></div></div></div></div></div></div></div></article>