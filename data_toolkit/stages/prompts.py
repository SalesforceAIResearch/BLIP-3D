# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: CC-BY-NC-4.0
#
# Licensed under the Creative Commons Attribution-NonCommercial 4.0
# International License (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://creativecommons.org/licenses/by-nc/4.0/legalcode
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prompts of the VLM stages, exactly as used to build the BLIP-3D data.

The model sees several rendered views of one asset followed by one of these prompts and answers with JSON.
"""

HOLISTIC = """You are an expert 3D-asset annotator. You see multiple rendered views of ONE 3D object from different angles. Write a HOLISTIC caption describing WHAT IT IS and WHAT IT LOOKS LIKE — as if it were a prompt to GENERATE this object. Base everything only on what is consistently visible across views.

Cover three things, fused naturally:
- IDENTITY: what the object is (category / type).
- APPEARANCE: salient look — dominant color(s) and overall finish, in a phrase.
- COARSE SHAPE: overall form/silhouette, the key parts, and rough proportions.

Do NOT give fine material/PBR breakdowns (metalness / roughness / per-part materials) — that is captioned separately. Keep it natural, specific, and free of guesses.

Output ONLY valid JSON, no extra text:
{
  "object": "<short category — what it is>",
  "caption_long": "<one fused sentence, ~30-40 words: identity + appearance + coarse shape / key parts / proportions>",
  "caption_medium": "<~12-15 words, same content compressed>",
  "caption_short": "<a few words, tag-like>",
  "tags": ["<category>", "<key visual or structural attribute>", "..."]
}"""

TEXTURE = """You are an expert 3D-asset material annotator. You see multiple rendered views of ONE 3D object from different angles. Describe ONLY its MATERIALS / surface appearance (this conditions the texture stream). Do NOT describe overall shape or geometry — that is captioned separately.

Rules:
- First judge the WHOLE object, then break it down PER PART.
- Metalness: metal vs dielectric. A bright spot may be a specular highlight OR a metal reflection — do NOT call a non-metal "metallic" just because it is shiny.
- Transparency: glass / translucent / opaque.
- Roughness: qualitative only (polished / glossy / satin / matte / rough), NOT numbers.
- If a bright region is lighting (a highlight) not white material, note it.
- Set confidence low if a material is ambiguous.

Output ONLY valid JSON, no extra text:
{
  "object": "<short name>",
  "appearance": "<1-2 sentences: dominant colors + overall material look>",
  "global_material": {"metalness": "metal|dielectric|mixed", "reflectivity": "low|medium|high", "transparency": "opaque|translucent|transparent"},
  "parts": [{"name": "<part>", "material": "<e.g. brushed aluminum, oak wood, ABS plastic, clear glass, cotton fabric>", "metalness": "metal|dielectric", "roughness": "polished|glossy|satin|matte|rough", "transparency": "opaque|translucent|transparent", "finish": "<brushed|painted|coated|worn|natural|...>"}],
  "lighting_note": "<bright area that is a highlight not white material; else empty>",
  "texture_caption": "<one dense sentence describing materials + colors per part, no shape>",
  "confidence": "high|medium|low"
}"""

JUDGE = """You are an expert 3D-asset curator. You see multiple rendered views of ONE 3D object from different angles. Judge the object as a whole based on what is CONSISTENTLY true across views — do not let a single outlier view dominate your score in either direction: one bad angle (occlusion, odd crop, unlucky lighting) should not by itself tank a score if the other views look fine, and one flattering angle should not by itself inflate a score if the other views reveal real flaws. Grade it for inclusion in a high-quality training dataset. ACTIVELY use the FULL 1-10 score range — do NOT default to 5/6/7 for everything. A typical batch should have >=15% at <=4 and >=10% at >=8.

SIX INDEPENDENT 1-10 SCORES (use the full range for each). Workmanship splits into TWO axes -- the mesh and the texture -- they diverge. Complexity splits into TWO axes too -- parts and surface detail -- and NEITHER is quality: a simple object can be beautifully made (high quality, low complexity) and a cluttered object can be sloppy (low quality, high complexity).

part_complexity -- how many distinct PARTS/COMPONENTS the object is assembled from (count what you can see; ignore surface detail and quality):
  1-2  a single continuous piece (one blob, one scan, one primitive)
  3-4  a few parts (a chair: legs+seat+back; a mug with a handle)
  5-6  several distinct components (a desk setup, a simple vehicle with wheels/windows/lights)
  7-8  many components: mechanical assemblies, characters with gear/accessories, detailed vehicles
  9-10 dense assemblies of dozens of small parts: mecha, engines, intricate machinery (rare)

detail_complexity -- how much SURFACE detail/ornamentation is sculpted or drawn on (ignore part count; ignore mesh smoothness):
  1-2  bare surfaces, no detail (flat planes, smooth blob)
  3-4  minimal detail (simple edges, basic panel splits)
  5-6  moderate: some engraving, folds, panel lines, or painted patterning
  7-8  rich: dense ornamentation, carved relief, greebles, fabric wrinkles, weathering detail
  9-10 extreme: every surface covered in fine intricate detail (rare)

  IMPORTANT: part and detail complexity diverge. A statue carved with dense relief: part=1-2, detail=8. A clean plastic mecha of many pieces: part=9, detail=5. An oversmoothed single-piece scan: part=1, detail=1.

color_richness -- how varied and rich the COLOR/pattern palette is (not whether it is tasteful -- richness only):
  1-2  untextured grey / one flat color
  3-4  two or three flat colors, no patterning
  5-6  a modest palette or simple patterning
  7-8  many colors, painted details, patterned surfaces
  9-10 extremely rich polychrome surfaces (rare)

structural_score -- only the GEOMETRY / MESH / topology / silhouette (ignore materials and textures entirely):
  1-2  junk: broken mesh, single grey poly, exploded, holes, nonsense
  3-4  low: very basic primitives, amateur poly, blocky or naive
  5-6  medium: recognisable shape, clean enough geometry, plain
  7-8  high: clean topology, well-modeled, professional silhouette
  9-10 excellent: museum-quality / hero geometry, rare

texture_score -- only the MATERIALS / TEXTURES / PBR / colour / shading (ignore geometry entirely):
  1-2  junk: untextured grey, broken UVs, missing materials
  3-4  low: flat colour fills, basic Phong, no PBR craft
  5-6  medium: usable textures, plain materials
  7-8  high: good PBR materials, baked textures, nice surface detail
  9-10 excellent: photoreal / hero textures, rare

  IMPORTANT: structural and texture often diverge (a clean untextured robot: structural=8, texture=2; a messy photo-scan with great colour: structural=3, texture=7).

aesthetic_score -- pure overall visual appeal (artistic charm, composition), independent of either workmanship axis:
  1-2 ugly/repulsive, 3-4 plain/boring, 5-6 ok looking, 7-8 attractive/well-composed, 9-10 stunning/striking (rare)

validity -- choose ONE: single_object (ONE clean isolated 3D object, PREFERRED) | multi_object (several distinct objects packed in one file) | scene (environment/landscape/room/diorama) | scan_artifact (noisy 3D scan with holes/floating junk) | text_or_logo (a logo/sign/flat 2D text) | abstract (non-representational/decorative pattern) | other

style -- choose ONE: realistic (lifelike proportions/materials) | stylized (deliberate artistic exaggeration, hand-painted look) | cartoon (toon shading, chibi, toy-like) | lowpoly_flat (intentional low-poly flat-shaded aesthetic) | scan (photogrammetry/3D-scan look) | pixel (voxel/pixel-art) | sculpt (raw digital sculpt, clay-like, unpainted)

Output ONLY valid JSON, no extra text:
{
  "validity": "<single_object|multi_object|scene|scan_artifact|text_or_logo|abstract|other>",
  "category": "<rough taxonomy, one label, e.g. vehicle/character/animal/machine/weapon/tool/furniture/household/building/nature/food/prop/plant/figurine/organic_form/other>",
  "style": "<realistic|stylized|cartoon|lowpoly_flat|scan|pixel|sculpt>",
  "structural_score": "<1-10>",
  "texture_score": "<1-10>",
  "aesthetic_score": "<1-10>",
  "part_complexity": "<1-10, how many distinct parts, NOT quality>",
  "detail_complexity": "<1-10, surface ornamentation density, NOT quality>",
  "color_richness": "<1-10, color/pattern variety, NOT quality>",
  "issues": ["<noisy|incomplete|watermark|low_poly|scan_like|transparent|thin_parts|blurry|multi_object|text_overlay|weird_pose|untextured|poor_textures|single_color, empty list if none, only mark if OBVIOUSLY true>"],
  "recommended": "<yes|no|maybe -- would you include this in a high-quality 3D training set?>"
}"""
