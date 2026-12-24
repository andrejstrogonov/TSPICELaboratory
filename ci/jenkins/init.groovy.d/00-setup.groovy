import jenkins.model.Jenkins
import hudson.security.HudsonPrivateSecurityRealm
import hudson.security.GlobalMatrixAuthorizationStrategy

def instance = Jenkins.get()

def password = System.getenv('TSPICE_ADMIN_PASSWORD') ?: 'Tsp1ce-Lab-CI-2026!'

if (!(instance.securityRealm instanceof HudsonPrivateSecurityRealm)) {
    instance.securityRealm = new HudsonPrivateSecurityRealm(false)
}

if (instance.securityRealm.getUser('admin') == null) {
    instance.securityRealm.createAccount('admin', password)
    println '[tspice-init] admin user created'
}

def auth = new GlobalMatrixAuthorizationStrategy()
auth.add(Jenkins.ADMINISTER, 'admin')
auth.add(Jenkins.READ, 'anonymous')
auth.add(Jenkins.READ, 'authenticated')
auth.add(hudson.model.Computer.BUILD, 'authenticated')
auth.add(hudson.model.Item.BUILD, 'authenticated')
auth.add(hudson.model.Item.CANCEL, 'authenticated')
auth.add(hudson.model.Item.CONFIGURE, 'authenticated')
auth.add(hudson.model.Item.READ, 'authenticated')
auth.add(hudson.model.Item.WORKSPACE, 'authenticated')
auth.add(hudson.model.Run.DELETE, 'authenticated')
auth.add(hudson.model.Run.UPDATE, 'authenticated')
auth.add(hudson.scm.SCM.TAG, 'authenticated')
instance.authorizationStrategy = auth

instance.save()
println '[tspice-init] security configured'
