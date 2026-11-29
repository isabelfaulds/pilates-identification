const test = require('node:test');
const assert = require('node:assert/strict');
const {options,queueVideos,checkStatus} = require('../tools/lagree/download.cjs');

test('batch defaults to requested low-rate interval',() => {
  assert.deepEqual(options(['--first','100']),{first:100,minDelay:30,maxDelay:44,list:false,force:false});
  assert.equal(options([]).minDelay,0);
  assert.throws(() => options(['--first','0']));
  assert.throws(() => options(['--min-delay','44','--max-delay','30']));
});

test('batch selection does not change training labels and names stay unique',() => {
  const rows=[
    {id:'a',name:'Child pose',url:'https://www.lagreeod.com/exercises/a',training_data:'0'},
    {id:'b',name:'Child pose',url:'https://www.lagreeod.com/exercises/b',training_data:'0'},
    {id:'c',name:'Bear',url:'https://www.lagreeod.com/exercises/c',training_data:'1'},
  ];
  const before=JSON.stringify(rows);
  const queue=queueVideos(rows,options(['--first','2']));
  assert.equal(queue.length,2);
  assert.match(queue[0].out,/child_pose__a\.mp4$/);
  assert.match(queue[1].out,/child_pose__b\.mp4$/);
  assert.equal(JSON.stringify(rows),before);
  assert.equal(queueVideos(rows,options([]))[0].name,'Bear');
});

test('invalid source URLs and counts are rejected',() => {
  assert.throws(() => queueVideos([],options(['--first','1'])));
  assert.throws(() => queueVideos([{name:'Bad',url:'https://example.com/',training_data:'1'}],options([])));
});

test('access denials and rate limiting are stopping conditions',() => {
  for(const status of [401,403,429]) assert.throws(() => checkStatus(status),/stopping/);
  assert.doesNotThrow(() => checkStatus(200));
  assert.throws(() => checkStatus(500));
});
