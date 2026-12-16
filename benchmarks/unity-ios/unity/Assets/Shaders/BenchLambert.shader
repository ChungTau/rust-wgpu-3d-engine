Shader "WGPU3DBench/Lambert"
{
    Properties
    {
        _BaseColor ("Base Color", Vector) = (1, 1, 1, 1)
        _InstanceTint ("Instance Tint", Vector) = (1, 1, 1, 1)
        _BaseMap ("Base Texture", 2D) = "white" {}
        _AlphaCutoff ("Alpha Cutoff", Float) = 0.0
        _SrcBlend ("Src Blend", Float) = 1.0
        _DstBlend ("Dst Blend", Float) = 0.0
        _ZWrite ("ZWrite", Float) = 1.0
        _Cull ("Cull", Float) = 2.0
    }
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Name "UniversalForward"
            Tags { "LightMode" = "UniversalForward" }

            Blend [_SrcBlend] [_DstBlend]
            ZWrite [_ZWrite]
            Cull [_Cull]

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            // Additional (point/spot) lights, declared as URP 17.x's own Lit/SimpleLit do:
            // Forward sets _ADDITIONAL_LIGHTS and shades at most the per-object limit (8);
            // Forward+ sets _CLUSTER_LIGHT_LOOP (Core.hlsl then defines _ADDITIONAL_LIGHTS and
            // USE_CLUSTER_LIGHT_LOOP) and shades every light of the pixel's cluster. _FORWARD_PLUS
            // is deprecated since 6.1 (ForwardPlusKeyword.deprecated.hlsl) and is not declared.
            // Each renderer's build strips the other's variants (ShaderScriptableStripper).
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _CLUSTER_LIGHT_LOOP

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                float2 uv : TEXCOORD0;
                float4 color : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 positionWS : TEXCOORD1;
                float3 normalWS : TEXCOORD2;
                float2 uv : TEXCOORD0;
                float4 color : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            TEXTURE2D(_BaseMap);
            SAMPLER(sampler_BaseMap);

            CBUFFER_START(UnityPerMaterial)
                float4 _BaseColor;
                float4 _BaseMap_ST;
                float _AlphaCutoff;
            CBUFFER_END

            UNITY_INSTANCING_BUFFER_START(Props)
                UNITY_DEFINE_INSTANCED_PROP(float4, _InstanceTint)
            UNITY_INSTANCING_BUFFER_END(Props)

            float4 _BenchAmbientColor; // rgb * intensity (linear)
            float4 _BenchDirLightDir;  // xyz = direction towards light
            float4 _BenchDirLightColor;

            Varyings vert(Attributes IN)
            {
                Varyings OUT;
                UNITY_SETUP_INSTANCE_ID(IN);
                UNITY_TRANSFER_INSTANCE_ID(IN, OUT);
                VertexPositionInputs posInputs = GetVertexPositionInputs(IN.positionOS.xyz);
                OUT.positionCS = posInputs.positionCS;
                OUT.positionWS = posInputs.positionWS;
                OUT.normalWS = TransformObjectToWorldNormal(IN.normalOS);
                OUT.uv = TRANSFORM_TEX(IN.uv, _BaseMap);
                float4 instTint = UNITY_ACCESS_INSTANCED_PROP(Props, _InstanceTint);
                OUT.color = IN.color * instTint;
                return OUT;
            }

            half4 frag(Varyings IN, bool isFrontFace : SV_IsFrontFace) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(IN);
                half4 texel = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, IN.uv);
                half4 baseCol = (half4)_BaseColor * texel * (half4)IN.color;
                if (_AlphaCutoff > 0.0 && baseCol.a < _AlphaCutoff)
                {
                    discard;
                }

                float3 n = normalize(IN.normalWS);
                if (!isFrontFace)
                {
                    n = -n;
                }

                float nDotL = max(dot(n, normalize(_BenchDirLightDir.xyz)), 0.0);
                float3 lightAcc = _BenchAmbientColor.rgb + _BenchDirLightColor.rgb * nDotL;

                #if defined(_ADDITIONAL_LIGHTS)
                // Cluster loop: GetAdditionalLightsCount() is 0 and LIGHT_LOOP_BEGIN walks the
                // cluster's lights (it needs inputData.positionWS and normalizedScreenSpaceUV);
                // indices start after URP_FP_DIRECTIONAL_LIGHTS_COUNT. The bench scenes have no
                // Unity directional light (_BenchDirLight* above), so none are skipped.
                // Per-object loop: GetAdditionalLightsCount() lights, mapped by GetAdditionalLight.
                uint pixelLightCount = GetAdditionalLightsCount();
                InputData inputData = (InputData)0;
                inputData.positionWS = IN.positionWS;
                inputData.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(IN.positionCS);
                LIGHT_LOOP_BEGIN(pixelLightCount)
                    Light addLight = GetAdditionalLight(lightIndex, IN.positionWS);
                    float nDotAdd = max(dot(n, addLight.direction), 0.0);
                    lightAcc += addLight.color * (addLight.distanceAttenuation * nDotAdd);
                LIGHT_LOOP_END
                #endif

                return half4(baseCol.rgb * (half3)lightAcc, baseCol.a);
            }
            ENDHLSL
        }
    }
}
