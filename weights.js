// Demo weights created for quick demo. Run python train.py to create better weights.
(function(){
  function seedRand(s){
    let t = s = (s + 0x6D2B79F5) | 0;
    return function(){
      t = Math.imul(t ^ t >>> 15, t | 1);
      t ^= t + Math.imul(t ^ t >>> 7, t | 61);
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    }
  }
  const rand = seedRand(42);
  const arch = [10,16,16,3];
  const flatSize = (10*16) + (16*16) + (3*16) + 16 + 16 + 3;
  const flat = [];
  for(let i=0;i<flatSize;i++) flat.push((rand()-0.5)*0.3);
  window.WEIGHTS = {flat: flat, arch: arch};
  // Note: run `python train.py` to generate better weights that will seek food by training with a shaped reward.
})();
