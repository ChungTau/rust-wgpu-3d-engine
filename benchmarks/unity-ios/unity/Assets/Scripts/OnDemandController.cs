using UnityEngine;
using UnityEngine.Rendering;

namespace WGPU3DBench
{
    /// <summary>
    /// Controls Unity OnDemandRendering.renderFrameInterval for fair idle comparisons.
    /// Restores full-rate rendering immediately on touch or explicit scene mutation.
    /// </summary>
    public sealed class OnDemandController : MonoBehaviour
    {
        public bool OnDemandEnabled { get; set; }
        public int IdleInterval { get; set; } = 60;
        private bool _dirtyThisFrame;

        public void MarkDirty()
        {
            _dirtyThisFrame = true;
            OnDemandRendering.renderFrameInterval = 1;
        }

        private void Update()
        {
            if (!OnDemandEnabled)
            {
                OnDemandRendering.renderFrameInterval = 1;
                return;
            }
            if (Input.touchCount > 0 || _dirtyThisFrame)
            {
                OnDemandRendering.renderFrameInterval = 1;
                _dirtyThisFrame = false;
            }
            else
            {
                OnDemandRendering.renderFrameInterval = Mathf.Max(1, IdleInterval);
            }
        }
    }
}
