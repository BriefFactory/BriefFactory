require('node:net').Socket.prototype.connect = function () { throw Error('OFFLINE_CHECK_NO_NETWORK'); };
